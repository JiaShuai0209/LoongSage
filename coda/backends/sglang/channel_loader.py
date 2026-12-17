"""SGLang custom weight loader that receives weights over a TransferMesh channel.

Registered with ``--custom-weight-loader`` and selected per request through the
``load_format`` of ``/update_weights_from_tensor``. The request carries no
weights, only the ``ChannelMeta`` JSON in a uint8 tensor; every TP worker
decodes it, opens (or reuses) its receiver channel and streams the weights into
``model.load_weights``. The caller wraps the request in
``/begin_weight_update`` and ``/end_weight_update``, so the quant post-processing
runs once after the stream.
"""

import base64
import dataclasses
import json
import logging
import pickle
from collections.abc import Iterable

import torch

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
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def load_full_round(model: torch.nn.Module, channel, meta) -> None:
    """Full round: optionally receive control frame, record loader and load."""
    from coda.backends.sglang.direct_write import record_full_load
    from coda.transfer_mesh.protocol import PROTOCOL_VERSION, SyncMode

    if meta.protocol_version >= PROTOCOL_VERSION:
        control = channel.receive_round_control(
            expected_table_epoch=meta.table_epoch,
            expected_sync_mode=SyncMode.FULL,
        )
        recording = record_full_load(
            model,
            channel.get_iterator(),
            manifest=control.manifest,
            table_epoch=control.table_epoch,
            static_excluded=getattr(model, "_coda_static_excluded", ()),
            expected_device=default_expected_device(),
        )
        if recording.manifest_digest != control.manifest_digest:
            from coda.transfer_mesh.protocol import ProtocolError

            raise ProtocolError(
                "manifest digest differs between control frame and loaded manifest"
            )
        model._coda_delta_recording = recording
    else:
        # Legacy protocol version 1 peer: full load only, no delta recording.
        model.load_weights(channel.get_iterator())


def load_delta_round(model: torch.nn.Module, channel, meta):
    """Delta round: validate control and apply frames into the recorded model."""
    from coda.backends.sglang.direct_write import apply_stream
    from coda.transfer_mesh.protocol import SyncMode

    recording = getattr(model, "_coda_delta_recording", None)
    if recording is None:
        raise RuntimeError(
            "delta update requested before a full recording round established "
            "the load mapping"
        )
    control = channel.receive_round_control(
        expected_table_epoch=recording.table_epoch,
        expected_manifest_digest=recording.manifest_digest,
        expected_sync_mode=SyncMode.DELTA,
    )
    frames = channel.iter_frames(
        expected_attempt_id=control.attempt_id,
        expected_table_epoch=recording.table_epoch,
        expected_sync_mode=SyncMode.DELTA,
    )
    return apply_stream(
        model,
        frames,
        recording,
        control=control,
        expected_device=default_expected_device(),
    )


def load_from_channel(model: torch.nn.Module, named_tensors: Iterable[tuple[str, torch.Tensor]]):
    """Receive one full or delta weight version from the TransferMesh channel."""
    from sglang.srt.utils.network import get_local_ip_auto

    from coda.transfer_mesh import ChannelMeta, create_receiver_channel
    from coda.transfer_mesh.protocol import SyncMode

    meta = ChannelMeta(**decode_channel_meta(named_tensors))
    meta = dataclasses.replace(meta, local_ip=get_local_ip_auto())
    try:
        channel = create_receiver_channel(meta)
        if meta.sync_mode is SyncMode.DELTA:
            return load_delta_round(model, channel, meta)
        load_full_round(model, channel, meta)
        return None
    except BaseException:
        # SGLang does not catch loader errors: this rank's scheduler exits after the log.
        logger.exception("Failed to load weights from TransferMesh channel (meta=%s)", meta)
        raise
