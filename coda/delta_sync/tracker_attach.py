"""Delta tracker eligibility, attachment and coordinate helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import torch

from coda.delta_sync.config import parse_delta_sync_config, required_config
from coda.delta_sync.contribution import ParallelCoords
from coda.delta_sync.tracker import (
    BucketKey,
    DeltaBitmapTracker,
    ShardEntry,
    view_dtype_for_param_dtype,
)
from coda.delta_sync.types import FullSendReason
from coda.transfer_mesh.protocol import TransferMode


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _first_not_none(*values):
    for value in values:
        if value is not None:
            return value
    return None

# ---------------------------------------------------------------------------
# Tracker eligibility and attachment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackerEligibility:
    eligible: bool
    reason: Optional[FullSendReason] = None
    detail: str = ""


def check_tracker_eligibility(
    config: Any,
    *,
    mode: Optional[TransferMode] = None,
) -> TrackerEligibility:
    """Return whether the configured optimizer can host the delta tracker.

    Only mode C attaches hooks/bitmaps; A never does.  Mode C is further
    limited to the distributed optimizer with chunked optimizer-state offload,
    GPU (non-CPU-offload) precision-aware optimizer, and without QAT.
    """
    if mode is None:
        mode = parse_delta_sync_config(config).mode
    if mode is not TransferMode.C:
        return TrackerEligibility(
            False, FullSendReason.DELTA_DISABLED, f"mode {mode.value}"
        )
    if bool(required_config(config, "trainer.qat")):
        return TrackerEligibility(False, FullSendReason.TRACKER_UNAVAILABLE, "qat")
    if bool(required_config(config, "trainer.forward_only")):
        return TrackerEligibility(
            False, FullSendReason.TRACKER_UNAVAILABLE, "forward_only"
        )
    if not bool(required_config(config, "megatron.ddp_config.use_distributed_optimizer")):
        return TrackerEligibility(
            False, FullSendReason.TRACKER_UNAVAILABLE, "not distributed optimizer"
        )
    if bool(required_config(config, "megatron.optimizer.optimizer_cpu_offload")):
        return TrackerEligibility(
            False, FullSendReason.TRACKER_UNAVAILABLE, "optimizer_cpu_offload"
        )
    if not bool(
        required_config(config, "megatron.optimizer.chunked_optimizer_state_offload")
    ):
        return TrackerEligibility(
            False,
            FullSendReason.TRACKER_UNAVAILABLE,
            "chunked_optimizer_state_offload disabled",
        )
    return TrackerEligibility(True)


@dataclass(frozen=True)
class TrackerInitResult:
    mode: TransferMode
    tracker: Optional[DeltaBitmapTracker] = None
    attached: Optional[AttachedDeltaTracker] = None
    reason: Optional[FullSendReason] = None
    detail: str = ""


def _optional_config(obj: Any, path: str) -> Any:
    current = obj
    for part in path.split("."):
        if isinstance(current, dict):
            if part not in current:
                return None
            current = current[part]
        else:
            if not hasattr(current, part):
                return None
            current = getattr(current, part)
    return current


def _offload_chunk_bf16_bytes(optimizer: Any) -> int:
    """Largest sum of optimizer parameter shard bytes inside one offload chunk.

    Megatron's ``optimizer_state_offload_chunk_size_mb`` soft limit counts
    *optimizer tensor state* bytes per chunk (per parameter:
    ``numel * sum(state_dtypes.itemsize)`` plus optimizer-owned master bytes),
    not model/parameter bytes.  The live loader therefore reports the exact
    parameter-shard bytes per chunk; when only the config exists we convert the
    target with the F32 Adam schema (two F32 moments + F32 master = 12 bytes per
    element) against BF16 parameter shards (2 bytes per element), i.e. /6.
    """
    best = 0
    for dist_opt in _iter_distributed_optimizers(optimizer):
        candidates = [
            getattr(dist_opt, "_optimizer_state_offloader", None),
            getattr(getattr(dist_opt, "optimizer", None), "_optimizer_state_offloader", None),
        ]
        for offloader in candidates:
            chunks = getattr(offloader, "chunks", None) if offloader is not None else None
            try:
                chunks = tuple(chunks or ())
            except TypeError:
                chunks = ()
            for chunk in chunks:
                params = getattr(chunk, "params", ())
                total = sum(
                    int(param.numel()) * int(param.element_size())
                    for param in params
                    if isinstance(param, torch.Tensor)
                )
                best = max(best, total)
    return best


def default_snapshot_budget_bytes(config: Any, optimizer: Any) -> Optional[int]:
    """Resolve the tracker pre-step snapshot budget in bytes.

    Order: explicit ``transfer_mesh.delta_sync.snapshot_budget_mb`` (0 means
    auto) -> largest BF16 parameter-shard bytes in one live offload chunk ->
    configured chunk target converted with the F32 Adam state schema.
    """
    raw_override = _optional_config(config, "transfer_mesh.delta_sync.snapshot_budget_mb")
    if raw_override is not None:
        mb = float(raw_override)
        if not math.isfinite(mb) or mb < 0:
            raise ValueError(
                "transfer_mesh.delta_sync.snapshot_budget_mb must be finite and >= 0"
            )
        if mb > 0:
            return int(mb * 1024 * 1024)
    live = _offload_chunk_bf16_bytes(optimizer)
    if live > 0:
        return live
    chunk_mb = _optional_config(config, "megatron.optimizer.optimizer_state_offload_chunk_size_mb")
    if chunk_mb is not None:
        value = float(chunk_mb)
        if value > 0:
            return int(value * 1024 * 1024) * 2 // 12
    return None


def initialize_delta_tracker(
    config: Any,
    optimizer: Any,
    *,
    attached_factory=None,
) -> TrackerInitResult:
    """Attach the tracker only for mode C; A registers no hooks or bitmaps."""
    mode = parse_delta_sync_config(config).mode
    if mode is not TransferMode.C:
        return TrackerInitResult(
            mode=mode,
            reason=FullSendReason.DELTA_DISABLED,
            detail=f"mode {mode.value}",
        )
    eligibility = check_tracker_eligibility(config, mode=mode)
    if not eligibility.eligible:
        return TrackerInitResult(
            mode=mode, reason=eligibility.reason, detail=eligibility.detail
        )
    try:
        if attached_factory is None:
            budget = default_snapshot_budget_bytes(config, optimizer)
            attached = build_tracker_for_optimizer(
                optimizer, snapshot_budget_bytes=budget
            )
        else:
            attached = attached_factory(optimizer)
    except (TrackerUnavailable, ValueError, TypeError) as exc:
        return TrackerInitResult(
            mode=mode,
            reason=FullSendReason.TRACKER_UNAVAILABLE,
            detail=str(exc),
        )
    return TrackerInitResult(
        mode=mode, tracker=attached.tracker, attached=attached
    )


def delta_coords(parallel_state: Any, dist_module: Any) -> ParallelCoords:
    """Build ParallelCoords from Megatron parallel state; never falls back."""
    dp_cp_group = parallel_state.get_data_parallel_group(with_context_parallel=True)
    ep_rank_getter = getattr(parallel_state, "get_expert_model_parallel_rank", None)
    ep_size_getter = getattr(
        parallel_state, "get_expert_model_parallel_world_size", None
    )
    if not callable(ep_size_getter):
        ep_size_getter = getattr(
            parallel_state, "get_expert_model_parallel_size", None
        )
    ep_rank = int(ep_rank_getter()) if callable(ep_rank_getter) else 0
    ep_size = int(ep_size_getter()) if callable(ep_size_getter) else 1
    etp_size_getter = getattr(
        parallel_state, "get_expert_tensor_parallel_world_size", None
    )
    etp_size = int(etp_size_getter()) if callable(etp_size_getter) else 1
    return ParallelCoords(
        tp_rank=int(parallel_state.get_tensor_model_parallel_rank()),
        pp_rank=int(parallel_state.get_pipeline_model_parallel_rank()),
        dp_cp_rank=int(dist_module.get_rank(group=dp_cp_group)),
        dp_cp_size=int(dist_module.get_world_size(group=dp_cp_group)),
        ep_rank=ep_rank,
        ep_size=ep_size,
        etp_size=etp_size,
    )

class TrackerUnavailable(RuntimeError):
    """The live optimizer structure cannot be instrumented by the tracker."""


@dataclass(frozen=True)
class LocalBitBinding:
    """One local optimizer shard's bitmap range and slice of its model param."""

    param_range: tuple[int, int]
    local_bit_start: int

    @property
    def length(self) -> int:
        return self.param_range[1] - self.param_range[0]


@dataclass(frozen=True)
class AttachedDeltaTracker:
    tracker: DeltaBitmapTracker
    bindings: dict[int, LocalBitBinding]

    def bindings_for_tasks(self, tasks: Sequence[Any]) -> dict[int, LocalBitBinding]:
        """Map task index -> local binding for tasks owning a live model param."""
        result: dict[int, LocalBitBinding] = {}
        for index, task in enumerate(tasks):
            param = _attr(task, "param_weight", None)
            if param is None:
                continue
            binding = self.bindings.get(id(param))
            if binding is not None:
                result[index] = binding
        return result


def _iter_distributed_optimizers(optimizer: Any) -> list[Any]:
    chained = getattr(optimizer, "chained_optimizers", None)
    if chained is not None:
        return list(chained)
    return [optimizer]


def _shard_to_model_param_map(dist_optimizer: Any) -> dict[int, Any]:
    mapping: dict[int, Any] = {}
    for model_attr, shard_attr in (
        ("model_float16_groups", "shard_float16_groups"),
        ("model_fp32_groups", "shard_fp32_groups"),
    ):
        model_groups = getattr(dist_optimizer, model_attr, None)
        shard_groups = getattr(dist_optimizer, shard_attr, None)
        if not model_groups or not shard_groups:
            continue
        for model_group, shard_group in zip(model_groups, shard_groups):
            for model_param, shard_param in zip(model_group, shard_group):
                if shard_param is not None:
                    mapping[id(shard_param)] = model_param
    return mapping


def build_tracker_for_optimizer(
    optimizer: Any,
    *,
    comparison_tile_bits: int = 1 << 20,
    attach: bool = True,
    snapshot_budget_bytes: Optional[int] = None,
) -> AttachedDeltaTracker:
    """Build (and attach) a :class:`DeltaBitmapTracker` on live Megatron optimizers.

    Supports both a single ``DistributedOptimizer`` and a ``ChainedOptimizer``
    holding dense and expert distributed optimizers.  Bucket keys are made
    globally unique inside the one tracker by offsetting each child
    optimizer's ``gbuf_idx``.
    """
    dist_opts = _iter_distributed_optimizers(optimizer)
    if not dist_opts:
        raise TrackerUnavailable("optimizer has no distributed optimizers")
    entries: list[ShardEntry] = []
    bucket_bit_lengths: dict[BucketKey, int] = {}
    inner_optimizers: list[Any] = []
    pending_bindings: list[tuple[Any, BucketKey, int, tuple[int, int]]] = []
    gbuf_base = 0
    shard_id = 0

    for dist_opt in dist_opts:
        inner = getattr(dist_opt, "optimizer", None)
        if inner is None:
            raise TrackerUnavailable("distributed optimizer has no inner optimizer")
        gbuf_ranges = getattr(dist_opt, "gbuf_ranges", None)
        param_gbuf_map = getattr(dist_opt, "model_param_gbuf_map", None)
        buffers = getattr(dist_opt, "buffers", None)
        if gbuf_ranges is None or param_gbuf_map is None or buffers is None:
            raise TrackerUnavailable("optimizer does not expose gbuf ranges")
        shard_map = _shard_to_model_param_map(dist_opt)
        inner_optimizers.append(inner)
        for group in inner.param_groups:
            for shard in group["params"]:
                model_param = shard_map.get(id(shard))
                if model_param is None:
                    raise TrackerUnavailable(
                        "inner optimizer parameter is not a known model-param shard"
                    )
                try:
                    gbuf_idx, dtype_key, bucket_idx = param_gbuf_map[model_param]
                    range_map = gbuf_ranges[gbuf_idx][dtype_key][bucket_idx][
                        "param_map"
                    ][model_param]
                except (KeyError, TypeError) as exc:
                    raise TrackerUnavailable(
                        f"model parameter has no gbuf range: {exc}"
                    ) from exc
                param_range_obj = range_map["param"]
                local_range_obj = range_map["gbuf_local"]
                param_range = (
                    int(param_range_obj.start),
                    int(param_range_obj.end),
                )
                gbuf_local_range = (
                    int(local_range_obj.start),
                    int(local_range_obj.end),
                )
                try:
                    view_dtype = view_dtype_for_param_dtype(shard.dtype)
                except ValueError as exc:
                    raise TrackerUnavailable(str(exc)) from exc
                buffer = buffers[gbuf_idx]
                bucket = buffer.buckets[bucket_idx]
                dp_group = getattr(buffer, "data_parallel_group", None)
                if dp_group is None:
                    dp_group = getattr(dist_opt, "data_parallel_group", None)
                if dp_group is None:
                    raise TrackerUnavailable("gbuf has no data-parallel group")
                local_bucket_numel = int(bucket.grad_data.numel()) // int(
                    dp_group.size()
                )
                global_gbuf_idx = gbuf_base + int(gbuf_idx)
                bucket_key: BucketKey = (global_gbuf_idx, int(bucket_idx))
                bucket_bit_lengths[bucket_key] = max(
                    bucket_bit_lengths.get(bucket_key, 0), local_bucket_numel
                )
                entries.append(
                    ShardEntry(
                        shard_id=shard_id,
                        optimizer_shard=shard,
                        gbuf_idx=global_gbuf_idx,
                        bucket_id=int(bucket_idx),
                        gbuf_local_range=gbuf_local_range,
                        param_range=param_range,
                        view_dtype=view_dtype,
                    )
                )
                pending_bindings.append(
                    (id(model_param), bucket_key, gbuf_local_range[0], param_range)
                )
                shard_id += 1
        gbuf_base += len(buffers)

    if not entries:
        raise TrackerUnavailable("optimizer has no trackable parameter shards")
    tracker = DeltaBitmapTracker(
        inner_optimizers[0],
        entries,
        bucket_bit_lengths,
        snapshot_budget_bytes=snapshot_budget_bytes,
        comparison_tile_bits=comparison_tile_bits,
        additional_optimizers=inner_optimizers[1:],
    )
    bindings: dict[int, LocalBitBinding] = {}
    for model_param_id, bucket_key, local_start, param_range in pending_bindings:
        bindings[model_param_id] = LocalBitBinding(
            param_range=param_range,
            local_bit_start=tracker.rank_bit_offset(bucket_key, local_start),
        )
    if attach:
        tracker.attach()
    return AttachedDeltaTracker(tracker=tracker, bindings=bindings)


