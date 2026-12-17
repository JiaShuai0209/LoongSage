"""SGLang custom weight loader that receives weights over a TransferMesh channel.

Registered with ``--custom-weight-loader`` and selected per request through the
``load_format`` of ``/update_weights_from_tensor``. The request carries no
weights, only the ``ChannelMeta`` JSON in a uint8 tensor; every TP worker
decodes it, opens (or reuses) its receiver channel and streams the weights into
``model.load_weights``. The caller wraps the request in
``/begin_weight_update`` and ``/end_weight_update``, so the quant post-processing
runs once after the stream.

v2 control semantics:
* ``delta_enabled=False`` is the A/B baseline: plain ``load_weights`` over the
  legacy iterator, no control frame, no recording.
* ``delta_enabled=True`` requires protocol version 2 and a control frame bound
  to the HTTP request fields.  Full rounds record the loader mapping under
  ``TorchDispatchMode`` and only replace the old mapping after the validated
  frame stream reached its end frame and was fully consumed.  Delta rounds apply
  direct writes and FULL/group tensors through the same one-pass loader.
"""

import base64
import dataclasses
import json
import logging
import pickle
from collections.abc import Iterable

import torch

from coda.delta_sync.types import TensorEncoding
from coda.transfer_mesh.protocol import (
    PROTOCOL_VERSION,
    ProtocolError,
    ProtocolVersionError,
    SyncMode,
    TransferMode,
    str_to_dtype,
)

logger = logging.getLogger(__name__)

LOADER_FQN = "coda.backends.sglang.channel_loader.load_from_channel"
META_TENSOR_NAME = "__coda_channel_meta__"


def encode_channel_meta(meta_dict: dict, tp_size: int) -> list[str]:
    """Build ``serialized_named_tensors`` for ``/update_weights_from_tensor``.

    SGLang deserializes entry ``tp_rank`` on each TP rank with its restricted
    unpickler, so this uses plain pickle (the tensor bytes travel inline)
    rather than ForkingPickler, whose shared-memory fds only resolve on the
    sender's host.
    """
    payload = torch.frombuffer(bytearray(json.dumps(meta_dict).encode()), dtype=torch.uint8)
    blob = base64.b64encode(pickle.dumps([(META_TENSOR_NAME, payload)])).decode()
    return [blob] * tp_size


def decode_channel_meta(named_tensors: Iterable[tuple[str, torch.Tensor]]) -> dict:
    tensors = dict(named_tensors)
    if set(tensors) != {META_TENSOR_NAME}:
        raise ValueError(f"expected only {META_TENSOR_NAME!r}, got {sorted(tensors)}")
    return json.loads(tensors[META_TENSOR_NAME].cpu().numpy().tobytes())


def default_expected_device() -> torch.device:
    """Production channels deliver CUDA tensors; CPU use is for local tests."""
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _full_tensors_from_frames(channel, meta, control, state: dict):
    frames = channel.iter_frames(
        expected_attempt_id=meta.attempt_id,
        expected_table_epoch=meta.table_epoch,
        expected_sync_mode=SyncMode.FULL,
        expected_protocol_version=PROTOCOL_VERSION,
        expected_base_version=meta.base_version,
        expected_target_version=meta.target_version,
        expected_group_epoch=meta.group_epoch,
        manifest=control.manifest,
    )
    for payload, frame in frames:
        for spec in frame.tensor_specs:
            if spec.encoding is not TensorEncoding.FULL:
                raise ProtocolError(
                    f"full round frame has non-FULL spec for {spec.name!r}"
                )
            dtype = str_to_dtype(spec.dtype)
            elem_size = torch.empty((), dtype=dtype).element_size()
            end = spec.value_offset + spec.numel() * elem_size
            raw = payload[spec.value_offset : end].clone()
            tensor = raw.view(dtype).reshape(spec.shape)
            yield (spec.name, tensor)
        if frame.is_end:
            state["end_seen"] = True
    state["exhausted"] = True


def load_full_round(model: torch.nn.Module, channel, meta) -> None:
    """Full round: baseline raw path or v2 control+recording+validated stream."""
    from coda.backends.sglang.direct_write import record_full_load

    if (
        not getattr(meta, "delta_enabled", False)
        or getattr(meta, "mode", TransferMode.A) is TransferMode.B
    ):
        # A/B baseline path: legacy full load only; no recording and no control frame.
        model.load_weights(channel.get_iterator())
        return
    if meta.protocol_version < PROTOCOL_VERSION:
        raise ProtocolVersionError(
            f"delta_enabled full round requires protocol_version "
            f"{PROTOCOL_VERSION}, got {meta.protocol_version}"
        )
    control = channel.receive_round_control(
        expected_table_epoch=meta.table_epoch,
        expected_attempt_id=meta.attempt_id,
        expected_sync_mode=SyncMode.FULL,
        expected_base_version=meta.base_version,
        expected_target_version=meta.target_version,
        expected_group_epoch=meta.group_epoch,
    )
    if control.table_epoch != meta.table_epoch or control.attempt_id != meta.attempt_id:
        raise ProtocolError("control frame does not match HTTP request identity")
    if control.protocol_version != meta.protocol_version:
        raise ProtocolError(
            f"protocol_version mismatch: control {control.protocol_version}, "
            f"request {meta.protocol_version}"
        )
    state = {"end_seen": False, "exhausted": False}
    recording = record_full_load(
        model,
        _full_tensors_from_frames(channel, meta, control, state),
        manifest=control.manifest,
        table_epoch=control.table_epoch,
        static_excluded=getattr(model, "_coda_static_excluded", ()),
        expected_device=default_expected_device(),
    )
    if not state["end_seen"] or not state["exhausted"]:
        raise ProtocolError(
            "full loader returned before consuming the complete validated stream"
        )
    if recording.manifest_digest != control.manifest_digest:
        raise ProtocolError(
            "manifest digest differs between control frame and loaded manifest"
        )
    if not recording.coverage_ok:
        raise ProtocolError(
            f"full recording coverage failed: {recording.invalid_reasons}"
        )
    recording.protocol_version = control.protocol_version
    recording.base_version = control.base_version
    recording.target_version = control.target_version
    recording.group_epoch = control.group_epoch
    model._coda_delta_recording = recording


def load_delta_round(model: torch.nn.Module, channel, meta) -> None:
    """Delta round: validate control and apply frames into the recorded model."""
    from coda.backends.sglang.direct_write import apply_stream

    if not getattr(meta, "delta_enabled", False):
        raise ProtocolError("delta round requested with delta_enabled=False")
    recording = getattr(model, "_coda_delta_recording", None)
    if recording is None:
        raise RuntimeError(
            "delta update requested before a full recording round established "
            "the load mapping"
        )
    if meta.table_epoch != recording.table_epoch:
        raise ProtocolError(
            f"table_epoch mismatch: request {meta.table_epoch}, recording "
            f"{recording.table_epoch}"
        )
    control = channel.receive_round_control(
        expected_table_epoch=meta.table_epoch,
        expected_manifest_digest=recording.manifest_digest,
        expected_attempt_id=meta.attempt_id,
        expected_sync_mode=SyncMode.DELTA,
        expected_base_version=meta.base_version,
        expected_target_version=meta.target_version,
        expected_group_epoch=meta.group_epoch,
    )
    if control.protocol_version != meta.protocol_version:
        raise ProtocolError(
            f"protocol_version mismatch: control {control.protocol_version}, "
            f"request {meta.protocol_version}"
        )
    if (
        recording.target_version is not None
        and control.base_version != recording.target_version
    ):
        raise ProtocolError(
            f"base_version {control.base_version} does not match committed "
            f"target_version {recording.target_version}"
        )
    if (
        recording.group_epoch is not None
        and control.group_epoch != recording.group_epoch
    ):
        raise ProtocolError(
            f"group_epoch {control.group_epoch} != committed "
            f"{recording.group_epoch}"
        )
    frames = channel.iter_frames(
        expected_attempt_id=meta.attempt_id,
        expected_table_epoch=meta.table_epoch,
        expected_sync_mode=SyncMode.DELTA,
        expected_protocol_version=PROTOCOL_VERSION,
        expected_base_version=meta.base_version,
        expected_target_version=meta.target_version,
        expected_group_epoch=meta.group_epoch,
        manifest=recording.manifest,
    )
    result = apply_stream(
        model,
        frames,
        recording,
        control=control,
        expected_device=default_expected_device(),
    )
    recording.base_version = control.base_version
    recording.target_version = control.target_version
    recording.group_epoch = control.group_epoch
    return result


def load_from_channel(model: torch.nn.Module, named_tensors: Iterable[tuple[str, torch.Tensor]]):
    """Receive one full or delta weight version from the TransferMesh channel."""
    from sglang.srt.utils.network import get_local_ip_auto

    from coda.transfer_mesh import ChannelMeta, create_receiver_channel

    meta = ChannelMeta(**decode_channel_meta(named_tensors))
    meta = dataclasses.replace(meta, local_ip=get_local_ip_auto())
    try:
        channel = create_receiver_channel(meta)
        if not meta.delta_enabled or meta.mode is TransferMode.B:
            # A/B baseline path is byte-for-byte the legacy loader.
            model.load_weights(channel.get_iterator())
            return None
        if meta.sync_mode is SyncMode.DELTA:
            return load_delta_round(model, channel, meta)
        load_full_round(model, channel, meta)
        return None
    except BaseException:
        # SGLang does not catch loader errors: this rank's scheduler exits after the log.
        logger.exception("Failed to load weights from TransferMesh channel (meta=%s)", meta)
        raise
