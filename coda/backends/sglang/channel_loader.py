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
import time
from collections.abc import Iterable
from typing import Optional

import torch

from coda.delta_sync.types import TensorEncoding
from coda.delta_sync.timing import precise_timing_enabled
from dataclasses import dataclass

from coda.delta_sync.reports import (
    RolloutDirectStats,
    RolloutRankReport,
)
from coda.transfer_mesh.protocol import (
    PROTOCOL_VERSION,
    ProtocolError,
    ProtocolVersionError,
    RoundIdentity,
    SyncMode,
    str_to_dtype,
    validate_round_identity,
)

logger = logging.getLogger(__name__)

LOADER_FQN = "coda.backends.sglang.channel_loader.load_from_channel"
META_TENSOR_NAME = "__coda_channel_meta__"


@dataclass
class FullLoadResult:
    recording: object = None


def _peak_memory_bytes() -> int:
    if torch.cuda.is_available():
        return max(
            int(torch.cuda.max_memory_allocated()),
            int(torch.cuda.memory_allocated()),
        )
    return 0


def _start_memory_accounting() -> int:
    if torch.cuda.is_available():
        start = int(torch.cuda.memory_allocated())
        torch.cuda.reset_peak_memory_stats()
        return start
    return 0


def _extra_memory_bytes(start_allocated: int) -> int:
    if torch.cuda.is_available():
        return max(0, int(torch.cuda.max_memory_allocated()) - int(start_allocated))
    return 0


def _wait_snapshot(channel) -> Optional[float]:
    getter = getattr(channel, "get_wait_seconds", None)
    if not callable(getter):
        return None
    return float(getter())


def _wait_delta(channel, before: Optional[float]) -> float:
    getter = getattr(channel, "get_wait_seconds", None)
    if before is None or not callable(getter):
        return 0.0
    return max(0.0, float(getter()) - float(before))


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
        if precise_timing_enabled() and torch.cuda.is_available():
            torch.cuda.synchronize()
        if frame.is_end:
            state["end_seen"] = True
    state["exhausted"] = True


def load_full_round(model: torch.nn.Module, channel, meta) -> FullLoadResult | None:
    """Full round: baseline raw path or v2 control+recording+validated stream."""
    from coda.backends.sglang.direct_write import record_full_load

    # A new full load supersedes any previous recording even if it fails midway.
    model._coda_delta_recording = None
    if not getattr(meta, "delta_enabled", False):
        # A/B baseline path: legacy full load only; no recording and no control frame.
        model.load_weights(channel.get_iterator())
        return None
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
        expected_protocol_version=meta.protocol_version,
    )
    state = {"end_seen": False, "exhausted": False}

    def tensor_stream():
        yield from _full_tensors_from_frames(channel, meta, control, state)

    recording = record_full_load(
        model,
        tensor_stream(),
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
    return FullLoadResult(recording=recording)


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
    validate_round_identity(
        RoundIdentity(table_epoch=meta.table_epoch),
        RoundIdentity(table_epoch=recording.table_epoch),
        context="request",
        order=("table_epoch",),
    )
    control = channel.receive_round_control(
        expected_table_epoch=meta.table_epoch,
        expected_manifest_digest=recording.manifest_digest,
        expected_attempt_id=meta.attempt_id,
        expected_sync_mode=SyncMode.DELTA,
        expected_base_version=meta.base_version,
        expected_target_version=meta.target_version,
        expected_group_epoch=meta.group_epoch,
        expected_protocol_version=meta.protocol_version,
    )
    validate_round_identity(
        RoundIdentity.from_control(control),
        RoundIdentity(
            base_version=recording.target_version,
            group_epoch=recording.group_epoch,
        ),
        context="control",
        order=("base_version", "group_epoch"),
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


def receive_round_with_report(model: torch.nn.Module, channel, meta):
    """Run one loader round and exchange its :class:`RolloutRankReport`.

    Legacy A/B rounds return ``(None, None)`` without a collective.  For v2
    rounds every receiver rank participates in the channel Gloo report
    exchange after loading (including a failure report, before re-raising the
    original error).  Returns ``(load_result, report)``.
    """
    rank = int(channel.rank)
    sync_mode = meta.sync_mode
    if not isinstance(sync_mode, SyncMode):
        sync_mode = SyncMode(sync_mode)
    if not getattr(meta, "delta_enabled", False):
        # Mode A legacy full load: still report receiver timing and memory.
        mem_start = _start_memory_accounting()
        wait_before = _wait_snapshot(channel)
        wall_start = time.perf_counter()
        try:
            model.load_weights(channel.get_iterator())
        except (ProtocolError, RuntimeError, ValueError, KeyError, OSError) as exc:
            wall = time.perf_counter() - wall_start
            wait = _wait_delta(channel, wait_before)
            report = RolloutRankReport(
                rank=rank,
                attempt_id=int(getattr(meta, "attempt_id", 0)),
                target_version=int(getattr(meta, "target_version", 0)),
                success=False,
                error=f"{type(exc).__name__}: {exc}",
                sync_mode=sync_mode,
                receiver_rules=None,
                direct_stats=RolloutDirectStats(),
                peak_memory_bytes=_peak_memory_bytes(),
                extra_memory_bytes=_extra_memory_bytes(mem_start),
                wait_seconds=wait,
                delta_seconds=0.0,
                raw_tensor_seconds=max(wall - wait, 0.0),
            )
            try:
                channel.exchange_rollout_reports(report)
            except (ProtocolError, RuntimeError, TimeoutError, OSError):
                logger.exception("failed to exchange rollout failure report")
            raise
        if precise_timing_enabled() and torch.cuda.is_available():
            torch.cuda.synchronize()
        wall = time.perf_counter() - wall_start
        wait = _wait_delta(channel, wait_before)
        report = RolloutRankReport(
            rank=rank,
            attempt_id=int(getattr(meta, "attempt_id", 0)),
            target_version=int(getattr(meta, "target_version", 0)),
            success=True,
            sync_mode=sync_mode,
            receiver_rules=None,
            direct_stats=RolloutDirectStats(),
            peak_memory_bytes=_peak_memory_bytes(),
            extra_memory_bytes=_extra_memory_bytes(mem_start),
            wait_seconds=wait,
            delta_seconds=0.0,
            raw_tensor_seconds=max(wall - wait, 0.0),
        )
        channel.exchange_rollout_reports(report)
        return None, report
    mem_start = _start_memory_accounting()
    wait_before = _wait_snapshot(channel)
    wall_start = time.perf_counter()
    try:
        if sync_mode is SyncMode.DELTA:
            result = load_delta_round(model, channel, meta)
            wall = time.perf_counter() - wall_start
            wait = _wait_delta(channel, wait_before)
            delta_seconds = min(
                float(getattr(result, "delta_seconds", 0.0)),
                max(wall - wait, 0.0),
            )
            raw_seconds = max(wall - wait - delta_seconds, 0.0)
            report = RolloutRankReport(
                rank=rank,
                attempt_id=int(meta.attempt_id),
                target_version=int(meta.target_version),
                success=True,
                sync_mode=sync_mode,
                receiver_rules=None,
                direct_stats=RolloutDirectStats(
                    direct_ops=int(result.direct_ops),
                    direct_elements=int(result.direct_elements),
                    loader_tensors=int(result.loader_tensors),
                    skipped_tensors=int(result.skipped_tensors),
                    post_load_weights_calls=int(result.post_load_weights_calls),
                ),
                peak_memory_bytes=_peak_memory_bytes(),
                extra_memory_bytes=_extra_memory_bytes(mem_start),
                wait_seconds=wait,
                delta_seconds=delta_seconds,
                raw_tensor_seconds=raw_seconds,
            )
        else:
            load_result = load_full_round(model, channel, meta)
            if precise_timing_enabled() and torch.cuda.is_available():
                torch.cuda.synchronize()
            wall = time.perf_counter() - wall_start
            wait = _wait_delta(channel, wait_before)
            recording = getattr(model, "_coda_delta_recording", None)
            rules = (
                recording.receiver_rules()
                if recording is not None and hasattr(recording, "receiver_rules")
                else None
            )
            report = RolloutRankReport(
                rank=rank,
                attempt_id=int(meta.attempt_id),
                target_version=int(meta.target_version),
                success=True,
                sync_mode=sync_mode,
                receiver_rules=rules,
                direct_stats=RolloutDirectStats(
                    recording_targets=(
                        int(len(recording.slice_targets))
                        if recording is not None
                        else 0
                    ),
                    static_excluded=(
                        int(len(recording.static_excluded))
                        if recording is not None
                        else 0
                    ),
                ),
                peak_memory_bytes=_peak_memory_bytes(),
                extra_memory_bytes=_extra_memory_bytes(mem_start),
                wait_seconds=wait,
                delta_seconds=0.0,
                raw_tensor_seconds=max(wall - wait, 0.0),
            )
            result = load_result
    except (ProtocolError, RuntimeError, ValueError, KeyError, OSError) as exc:
        wall = time.perf_counter() - wall_start
        report = RolloutRankReport(
            rank=rank,
            attempt_id=int(meta.attempt_id),
            target_version=int(meta.target_version),
            success=False,
            error=f"{type(exc).__name__}: {exc}",
            sync_mode=sync_mode,
            receiver_rules=None,
            direct_stats=RolloutDirectStats(),
            peak_memory_bytes=_peak_memory_bytes(),
            extra_memory_bytes=_extra_memory_bytes(mem_start),
            wait_seconds=_wait_delta(channel, wait_before),
            delta_seconds=0.0,
            raw_tensor_seconds=max(wall, 0.0),
        )
        try:
            channel.exchange_rollout_reports(report)
        except (ProtocolError, RuntimeError, TimeoutError, OSError):
            logger.exception("failed to exchange rollout failure report")
        raise
    channel.exchange_rollout_reports(report)
    return result, report


def load_from_channel(model: torch.nn.Module, named_tensors: Iterable[tuple[str, torch.Tensor]]):
    """Receive one full or delta weight version from the TransferMesh channel."""
    from sglang.srt.utils.network import get_local_ip_auto

    from coda.transfer_mesh import ChannelMeta, create_receiver_channel

    meta = ChannelMeta(**decode_channel_meta(named_tensors))
    meta = dataclasses.replace(meta, local_ip=get_local_ip_auto())
    try:
        channel = create_receiver_channel(meta)
        result, _report = receive_round_with_report(model, channel, meta)
        return result
    except BaseException:
        # SGLang does not catch loader errors: this rank's scheduler exits after the log.
        logger.exception("Failed to load weights from TransferMesh channel (meta=%s)", meta)
        raise
