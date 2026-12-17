"""Production integration helpers for delta weight synchronization.

This module keeps the Megatron/Bridge-facing glue as pure, testable pieces:

* tracker eligibility and attachment (dual-optimizer aware);
* mapping-aware contribution-table construction from Bridge conversion tasks,
  including the static-FULL fallback for unknown mappings;
* round planning and structured :class:`WeightSyncReport` results.

Coordinate conventions are documented in :mod:`coda.delta_sync.contribution`:
local bitmap bits are rank-local, region ranks are training-group-local, and
HF coordinates are flattened final-output offsets.  Bridge mapping kinds are
dispatched by class name so this module never imports Bridge or Megatron.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import torch

from coda.delta_sync.contribution import (
    BitRegion,
    ContributionError,
    ContributionTable,
    ContributionTableBuilder,
    ParallelCoords,
    ReplicatedOwner,
    direct_regions,
    fused_expert_regions,
    fused_gated_expert_regions,
    gated_mlp_regions,
    qkv_hf_shapes,
    qkv_regions,
    replicated_regions,
    restrict_regions_to_local_range,
    sharded_regions,
    truncated_vocab_regions,
)
from coda.delta_sync.pack import (
    PackStats,
    StreamingBitmapSource,
    StreamingWeightPacker,
)
from coda.delta_sync.plan import (
    DependencyGroup,
    Plan,
    all_reduce_decision_inputs,
    build_plan,
    count_local_changes,
    groups_from_table,
)
from coda.delta_sync.receiver_rules import (
    ReceiverRules,
    apply_receiver_rules,
    receiver_rules_digest,
)
from coda.delta_sync.safetensors_header import (
    CheckpointHeaderError,
    MappingShapeUnavailable,
)
from coda.delta_sync.config import parse_delta_sync_config, required_config
from coda.delta_sync.reports import (
    RolloutRankReport,
    RolloutReportValidation,
    WeightSyncCapability,
    WeightSyncReport,
    validate_rollout_reports,
)
from coda.delta_sync.tracker import (
    BucketKey,
    DeltaBitmapTracker,
    ShardEntry,
    view_dtype_for_param_dtype,
)
from coda.delta_sync.types import FullSendReason, TensorEncoding
from coda.transfer_mesh.protocol import (
    PROTOCOL_VERSION,
    ManifestEntry,
    RoundControl,
    SyncMode,
    TransferMode,
    manifest_digest,
    validate_manifest_entries,
)


# ---------------------------------------------------------------------------
# Small config / attribute helpers
# ---------------------------------------------------------------------------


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

    Only mode C attaches hooks/bitmaps; A and B never do.  Mode C is further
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


def initialize_delta_tracker(
    config: Any,
    optimizer: Any,
    *,
    attached_factory=None,
) -> TrackerInitResult:
    """Attach the tracker only for mode C; A/B register no hooks or bitmaps."""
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
    factory = attached_factory or build_tracker_for_optimizer
    try:
        attached = factory(optimizer)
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
    return ParallelCoords(
        tp_rank=int(parallel_state.get_tensor_model_parallel_rank()),
        pp_rank=int(parallel_state.get_pipeline_model_parallel_rank()),
        dp_cp_rank=int(dist_module.get_rank(group=dp_cp_group)),
        dp_cp_size=int(dist_module.get_world_size(group=dp_cp_group)),
    )


def select_weight_sync_capability(
    config: Any,
    tasks: Sequence[Any],
    geometry: ModelGeometry,
    checkpoint_header: Any,
) -> WeightSyncCapability:
    """Mode C capability: unknown-mapping header failure falls back to whole-run B."""
    mode = parse_delta_sync_config(config).mode
    if mode is not TransferMode.C:
        return WeightSyncCapability(
            mode=mode,
            full_send_reason=FullSendReason.DELTA_DISABLED,
            detail=f"mode {mode.value}",
        )
    try:
        probe_unknown_mapping_outputs(tasks, geometry, checkpoint_header)
    except (MappingShapeUnavailable, CheckpointHeaderError) as exc:
        return WeightSyncCapability(
            mode=TransferMode.B,
            full_send_reason=FullSendReason.UNSUPPORTED_MAPPING,
            detail=str(exc),
        )
    return WeightSyncCapability(mode=TransferMode.C)


def resolve_global_weight_sync_mode(
    configured_mode: TransferMode,
    capabilities: Sequence[WeightSyncCapability],
) -> WeightSyncCapability:
    """All training ranks must agree; any mode-C rank falling back forces B."""
    if not isinstance(configured_mode, TransferMode):
        raise TypeError(f"configured_mode must be TransferMode, got {configured_mode!r}")
    if configured_mode is not TransferMode.C:
        return WeightSyncCapability(
            mode=configured_mode,
            full_send_reason=FullSendReason.DELTA_DISABLED,
            detail=f"configured mode {configured_mode.value}",
        )
    if not capabilities:
        raise ValueError("no worker capabilities supplied for mode C")
    fallback = [cap for cap in capabilities if cap.mode is not TransferMode.C]
    if fallback:
        reason = next(
            (
                cap.full_send_reason
                for cap in fallback
                if cap.full_send_reason is not None
            ),
            FullSendReason.UNSUPPORTED_MAPPING,
        )
        return WeightSyncCapability(
            mode=TransferMode.B,
            full_send_reason=reason,
            detail="; ".join(cap.detail for cap in fallback if cap.detail),
        )
    return WeightSyncCapability(mode=TransferMode.C)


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


# ---------------------------------------------------------------------------
# Bridge conversion-task adapter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelGeometry:
    """Model-scoped constants needed to size HF outputs for mappings."""

    num_heads: int = 0
    num_query_groups: int = 0
    head_size: int = 0
    hidden_size: int = 0
    vocab_size: Optional[int] = None
    num_experts: int = 0
    output_gate: bool = False
    default_dtype: torch.dtype = torch.bfloat16

    @classmethod
    def from_config(cls, config: Any, *, default_dtype: torch.dtype = torch.bfloat16) -> "ModelGeometry":
        num_heads = int(
            _first_not_none(
                _attr(config, "num_attention_heads", None),
                _attr(config, "num_heads", None),
                0,
            )
        )
        num_query_groups = int(
            _first_not_none(
                _attr(config, "num_query_groups", None),
                _attr(config, "num_key_value_heads", None),
                num_heads,
            )
        )
        hidden_size = int(
            _first_not_none(
                _attr(config, "hidden_size", None), _attr(config, "d_model", None), 0
            )
        )
        head_size = int(
            _first_not_none(
                _attr(config, "kv_channels", None),
                _attr(config, "head_dim", None),
                hidden_size // num_heads if num_heads else 0,
            )
        )
        vocab_size = _attr(config, "vocab_size", None)
        num_experts = int(
            _first_not_none(
                _attr(config, "num_moe_experts", None),
                _attr(config, "num_experts", None),
                0,
            )
        )
        output_gate = bool(
            _attr(config, "attention_output_gate", False)
        )
        cfg_dtype = _attr(config, "torch_dtype", None) or _attr(config, "dtype", None)
        if isinstance(cfg_dtype, torch.dtype):
            default_dtype = cfg_dtype
        return cls(
            num_heads=num_heads,
            num_query_groups=num_query_groups,
            head_size=head_size,
            hidden_size=hidden_size,
            vocab_size=int(vocab_size) if vocab_size is not None else None,
            num_experts=num_experts,
            output_gate=output_gate,
            default_dtype=default_dtype,
        )


_MAPPING_KINDS = {
    "DirectMapping": "direct",
    "ReplicatedMapping": "replicated",
    "ColumnParallelMapping": "column",
    "RowParallelMapping": "row",
    "QKVMapping": "qkv",
    "GatedMLPMapping": "gated_mlp",
    "FusedGatedExpertMapping": "fused_gated_expert",
    "FusedExpertMapping": "fused_expert",
    "TruncatedVocabMapping": "truncated_vocab",
}

_GROUPED_KINDS = frozenset({"fused_gated_expert", "fused_expert"})


def _mapping_kind(mapping: Any) -> str:
    override = _attr(mapping, "mapping_kind", None)
    if override:
        return str(override)
    name = type(mapping).__name__
    if name.endswith("Reference"):
        name = name[: -len("Reference")]
    if name == "_LooseGatedMLPMapping":
        name = "GatedMLPMapping"
    if name == "AutoMapping":
        inner = _first_not_none(
            _attr(mapping, "_mapping", None),
            _attr(mapping, "_detected_type", None),
        )
        if inner is None:
            return "unsupported"
        name = inner if isinstance(inner, str) else type(inner).__name__
        if name.endswith("Reference"):
            name = name[: -len("Reference")]
    return _MAPPING_KINDS.get(name, "unsupported")


def _mapping_rank(mapping: Any, task: Any, name: str) -> int:
    value = _first_not_none(_attr(task, name, None), _attr(mapping, name, None))
    if value is None:
        raise AttributeError(
            f"mapping {type(mapping).__name__} has no {name} attribute"
        )
    return int(value)


def _parse_expert_number(global_param_name: str) -> Optional[int]:
    match = re.search(r"experts\.(\d+)", str(global_param_name))
    return int(match.group(1)) if match else None


@dataclass(frozen=True)
class _OutputDesc:
    task_index: int
    output_index: int
    hf_name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    mapping_type: str
    kind: str
    full_send_reason: Optional[FullSendReason]
    params: Mapping[str, Any] = field(default_factory=dict)
    grouped: bool = False


def _task_output_dtype(task: Any, param: Any, geometry: ModelGeometry) -> torch.dtype:
    weight_dtype = _attr(task, "weight_dtype", None)
    if isinstance(weight_dtype, torch.dtype):
        return weight_dtype
    if isinstance(param, torch.Tensor):
        return param.dtype
    param_dtype = _attr(task, "param_dtype", None)
    if isinstance(param_dtype, torch.dtype):
        return param_dtype
    return geometry.default_dtype


def _hf_output_specs(task: Any) -> Optional[list[tuple[str, tuple[int, ...], torch.dtype]]]:
    specs = _attr(task, "hf_output_specs", None)
    if specs is None:
        return None
    result = []
    for entry in specs:
        if isinstance(entry, Mapping):
            name = entry["name"]
            shape = tuple(entry["shape"])
            dtype = entry.get("dtype", torch.float32)
        else:
            name, shape, dtype = entry
            shape = tuple(shape)
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype.replace("torch.", ""))
        result.append((str(name), tuple(int(d) for d in shape), dtype))
    return result


def _static_outputs(
    *,
    task: Any,
    mapping: Any,
    task_index: int,
    reason: FullSendReason,
    geometry: ModelGeometry,
    local_shape: tuple[int, ...],
    dtype: torch.dtype,
    mapping_type: str,
    checkpoint_header: Any,
) -> tuple[_OutputDesc, ...]:
    del geometry, local_shape, dtype
    hf_param = _attr(mapping, "hf_param", None) if mapping is not None else None
    if hf_param is None:
        hf_param = _attr(task, "hf_name", None)
    if isinstance(hf_param, Mapping):
        names = [str(value) for value in hf_param.values()]
    elif hf_param is not None:
        names = [str(hf_param)]
    else:
        names = [str(_attr(task, "param_name", f"task_{task_index}"))]
    if checkpoint_header is None:
        raise MappingShapeUnavailable(
            f"checkpoint header required for static FULL output(s) {names}"
        )
    outputs = []
    for name in names:
        found = checkpoint_header.lookup(name)
        if found is None:
            raise MappingShapeUnavailable(
                f"unknown mapping output {name!r} is not present in the HF "
                "checkpoint safetensors header"
            )
        shape, out_dtype = found
        outputs.append((name, tuple(int(d) for d in shape), out_dtype))
    return tuple(
        _OutputDesc(
            task_index=task_index,
            output_index=index,
            hf_name=name,
            shape=shape,
            dtype=out_dtype,
            mapping_type=mapping_type,
            kind="static",
            full_send_reason=reason,
        )
        for index, (name, shape, out_dtype) in enumerate(outputs)
    )


def describe_task_outputs(
    task: Any,
    geometry: ModelGeometry,
    task_index: int,
    *,
    checkpoint_header: Any = None,
) -> tuple[_OutputDesc, ...]:
    """Describe the final HF outputs produced by one Bridge conversion task.

    Unknown mapping types never raise: they become static FULL outputs with
    ``FullSendReason.UNSUPPORTED_MAPPING``.  If their shapes cannot be derived
    from the mapping, the caller-provided ``task.hf_output_specs`` is used
    (or ``hf_shape`` for a single output).
    """
    def static_outputs(**kwargs):
        return _static_outputs(checkpoint_header=checkpoint_header, **kwargs)

    mapping = _attr(task, "mapping", None)
    mapping_type = type(mapping).__name__ if mapping is not None else "None"
    kind = _mapping_kind(mapping) if mapping is not None else "unsupported"
    param = _attr(task, "param_weight", None)
    local_shape = (
        tuple(int(d) for d in param.shape)
        if isinstance(param, torch.Tensor)
        else tuple(int(d) for d in (_attr(task, "param_shape", ()) or ()))
    )
    dtype = _task_output_dtype(task, param, geometry)
    if mapping is not None and (
        _attr(mapping, "permute_dims", None) is not None
        or bool(_attr(mapping, "transpose_on_export", False))
    ):
        return static_outputs(
            task=task,
            mapping=mapping,
            task_index=task_index,
            reason=FullSendReason.PERMUTE_TRANSFORM,
            geometry=geometry,
            local_shape=local_shape,
            dtype=dtype,
            mapping_type=mapping_type,
        )
    if mapping is None or kind == "unsupported":
        return static_outputs(
            task=task,
            mapping=mapping,
            task_index=task_index,
            reason=FullSendReason.UNSUPPORTED_MAPPING,
            geometry=geometry,
            local_shape=local_shape,
            dtype=dtype,
            mapping_type=mapping_type,
        )
    hf_param = _attr(mapping, "hf_param", None)
    global_param = str(
        _first_not_none(
            _attr(task, "global_param_name", None),
            _attr(mapping, "megatron_param", ""),
        )
    )
    if kind in ("direct", "replicated"):
        if not local_shape:
            return static_outputs(
                task=task,
                mapping=mapping,
                task_index=task_index,
                reason=FullSendReason.OWNER_UNKNOWN,
                geometry=geometry,
                local_shape=local_shape,
                dtype=dtype,
                mapping_type=mapping_type,
            )
        name = str(hf_param)
        return (
            _OutputDesc(
                task_index=task_index,
                output_index=0,
                hf_name=name,
                shape=local_shape,
                dtype=dtype,
                mapping_type=mapping_type,
                kind=kind,
                full_send_reason=None,
                params={
                    "owner_tp_rank": 0,
                    "owner_pp_rank": _attr(task, "pp_rank", None),
                },
            ),
        )
    if kind in ("column", "row"):
        if not local_shape or not isinstance(hf_param, str):
            return static_outputs(
                task=task,
                mapping=mapping,
                task_index=task_index,
                reason=FullSendReason.OWNER_UNKNOWN,
                geometry=geometry,
                local_shape=local_shape,
                dtype=dtype,
                mapping_type=mapping_type,
            )
        tp_size = _mapping_rank(mapping, task, "tp_size")
        tp_rank = _mapping_rank(mapping, task, "tp_rank")
        if kind == "row" and len(local_shape) == 1:
            return (
                _OutputDesc(
                    task_index=task_index,
                    output_index=0,
                    hf_name=hf_param,
                    shape=local_shape,
                    dtype=dtype,
                    mapping_type=mapping_type,
                    kind="replicated",
                    full_send_reason=None,
                    params={
                        "owner_tp_rank": 0,
                        "owner_pp_rank": _attr(task, "pp_rank", None),
                    },
                ),
            )
        if tp_size <= 0:
            return static_outputs(
                task=task,
                mapping=mapping,
                task_index=task_index,
                reason=FullSendReason.OWNER_UNKNOWN,
                geometry=geometry,
                local_shape=local_shape,
                dtype=dtype,
                mapping_type=mapping_type,
            )
        shard_dim = 0 if kind == "column" else 1
        if shard_dim >= len(local_shape):
            return static_outputs(
                task=task,
                mapping=mapping,
                task_index=task_index,
                reason=FullSendReason.OWNER_UNKNOWN,
                geometry=geometry,
                local_shape=local_shape,
                dtype=dtype,
                mapping_type=mapping_type,
            )
        global_shape = list(local_shape)
        global_shape[shard_dim] *= tp_size
        global_shape_tuple = tuple(global_shape)
        if (
            kind == "column"
            and geometry.vocab_size is not None
            and len(global_shape_tuple) == 2
            and _is_vocab_output(hf_param)
            and global_shape_tuple[0] != geometry.vocab_size
            and global_shape_tuple[0] >= geometry.vocab_size
        ):
            return (
                _OutputDesc(
                    task_index=task_index,
                    output_index=0,
                    hf_name=hf_param,
                    shape=(geometry.vocab_size, global_shape_tuple[1]),
                    dtype=dtype,
                    mapping_type=mapping_type,
                    kind="truncated_vocab",
                    full_send_reason=None,
                    params={
                        "org_vocab_size": geometry.vocab_size,
                        "hidden_size": global_shape_tuple[1],
                        "padded_vocab_size": global_shape_tuple[0],
                        "tp_rank": tp_rank,
                        "tp_size": tp_size,
                    },
                ),
            )
        return (
            _OutputDesc(
                task_index=task_index,
                output_index=0,
                hf_name=hf_param,
                shape=global_shape_tuple,
                dtype=dtype,
                mapping_type=mapping_type,
                kind=kind,
                full_send_reason=None,
                params={
                    "shard_dim": shard_dim,
                    "tp_rank": tp_rank,
                    "tp_size": tp_size,
                },
            ),
        )
    if kind == "qkv":
        if not isinstance(hf_param, Mapping) or not all(
            key in hf_param for key in ("q", "k", "v")
        ):
            return static_outputs(
                task=task,
                mapping=mapping,
                task_index=task_index,
                reason=FullSendReason.OWNER_UNKNOWN,
                geometry=geometry,
                local_shape=local_shape,
                dtype=dtype,
                mapping_type=mapping_type,
            )
        is_bias = len(local_shape) == 1 or bool(
            _first_not_none(_attr(task, "is_bias", None), _attr(mapping, "is_bias", False))
        )
        hidden_size = int(geometry.hidden_size or (local_shape[-1] if local_shape else 0))
        try:
            shapes = qkv_hf_shapes(
                num_heads=geometry.num_heads,
                num_query_groups=geometry.num_query_groups,
                head_size=geometry.head_size,
                hidden_size=hidden_size,
                output_gate=geometry.output_gate,
                is_bias=is_bias,
            )
        except (ValueError, ZeroDivisionError):
            return static_outputs(
                task=task,
                mapping=mapping,
                task_index=task_index,
                reason=FullSendReason.OWNER_UNKNOWN,
                geometry=geometry,
                local_shape=local_shape,
                dtype=dtype,
                mapping_type=mapping_type,
            )
        tp_rank = _mapping_rank(mapping, task, "tp_rank")
        tp_size = _mapping_rank(mapping, task, "tp_size")
        params = {
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "num_heads": geometry.num_heads,
            "num_query_groups": geometry.num_query_groups,
            "head_size": geometry.head_size,
            "hidden_size": hidden_size,
            "output_gate": geometry.output_gate,
            "is_bias": is_bias,
        }
        return tuple(
            _OutputDesc(
                task_index=task_index,
                output_index=index,
                hf_name=str(hf_param[key]),
                shape=shape,
                dtype=dtype,
                mapping_type=mapping_type,
                kind="qkv",
                full_send_reason=None,
                params=params,
            )
            for index, (key, shape) in enumerate(
                zip(("q", "k", "v"), shapes)
            )
        )
    if kind == "gated_mlp":
        if (
            not isinstance(hf_param, Mapping)
            or "gate" not in hf_param
            or "up" not in hf_param
            or not local_shape
            or local_shape[0] % 2 != 0
        ):
            return static_outputs(
                task=task,
                mapping=mapping,
                task_index=task_index,
                reason=FullSendReason.OWNER_UNKNOWN,
                geometry=geometry,
                local_shape=local_shape,
                dtype=dtype,
                mapping_type=mapping_type,
            )
        tp_size = _mapping_rank(mapping, task, "tp_size")
        tp_rank = _mapping_rank(mapping, task, "tp_rank")
        gate_shape = (local_shape[0] // 2 * tp_size, *local_shape[1:])
        params = {
            "gate_shape": gate_shape,
            "up_shape": gate_shape,
            "tp_rank": tp_rank,
            "tp_size": tp_size,
        }
        return tuple(
            _OutputDesc(
                task_index=task_index,
                output_index=index,
                hf_name=str(hf_param[key]),
                shape=gate_shape,
                dtype=dtype,
                mapping_type=mapping_type,
                kind="gated_mlp",
                full_send_reason=None,
                params=params,
            )
            for index, key in enumerate(("gate", "up"))
        )
    if kind in ("fused_gated_expert", "fused_expert"):
        if not isinstance(hf_param, str):
            return static_outputs(
                task=task,
                mapping=mapping,
                task_index=task_index,
                reason=FullSendReason.OWNER_UNKNOWN,
                geometry=geometry,
                local_shape=local_shape,
                dtype=dtype,
                mapping_type=mapping_type,
            )
        ep_size = _mapping_rank(mapping, task, "ep_size")
        ep_rank = _mapping_rank(mapping, task, "ep_rank")
        etp_size = _mapping_rank(mapping, task, "etp_size")
        etp_rank = _mapping_rank(mapping, task, "etp_rank")
        num_experts = int(
            _first_not_none(
                _attr(task, "num_experts", None),
                geometry.num_experts,
                0,
            )
        )
        expert_number = _parse_expert_number(global_param)
        if (
            num_experts <= 0
            or ep_size <= 0
            or etp_size <= 0
            or not local_shape
            or expert_number is None
        ):
            return static_outputs(
                task=task,
                mapping=mapping,
                task_index=task_index,
                reason=FullSendReason.EP_ORDER_UNKNOWN,
                geometry=geometry,
                local_shape=local_shape,
                dtype=dtype,
                mapping_type=mapping_type,
            )
        local_experts = num_experts // ep_size
        local_expert_id = expert_number % local_experts if local_experts else -1
        params = {
            "num_experts": num_experts,
            "ep_rank": ep_rank,
            "ep_size": ep_size,
            "etp_rank": etp_rank,
            "etp_size": etp_size,
            "local_expert_id": local_expert_id,
        }
        if kind == "fused_gated_expert":
            if len(local_shape) < 2 or local_shape[0] % 2 != 0:
                return static_outputs(
                    task=task,
                    mapping=mapping,
                    task_index=task_index,
                    reason=FullSendReason.OWNER_UNKNOWN,
                    geometry=geometry,
                    local_shape=local_shape,
                    dtype=dtype,
                    mapping_type=mapping_type,
                )
            intermediate_size = local_shape[0] // 2 * etp_size
            hidden_size = local_shape[1]
            shape = (num_experts, 2 * intermediate_size, hidden_size)
            params["intermediate_size"] = intermediate_size
            params["hidden_size"] = hidden_size
        else:
            explicit = _hf_output_specs(task)
            if explicit is not None and len(explicit) == 1:
                shape = explicit[0][1]
                if explicit[0][2] is not None:
                    dtype = explicit[0][2]
                expert_shape = shape[1:]
            else:
                shard_dim = int(
                    _first_not_none(
                        _attr(task, "shard_dim", None),
                        _attr(mapping, "shard_dim", None),
                        1 if len(local_shape) >= 2 and "down_proj" in hf_param else 0,
                    )
                )
                if not 0 <= shard_dim < len(local_shape):
                    return static_outputs(
                        task=task,
                        mapping=mapping,
                        task_index=task_index,
                        reason=FullSendReason.OWNER_UNKNOWN,
                        geometry=geometry,
                        local_shape=local_shape,
                        dtype=dtype,
                        mapping_type=mapping_type,
                    )
                expert_shape_list = list(local_shape)
                expert_shape_list[shard_dim] *= etp_size
                expert_shape = tuple(expert_shape_list)
                shape = (num_experts, *expert_shape)
            params["expert_shape"] = tuple(expert_shape)
            params["shard_dim"] = int(
                _first_not_none(
                    _attr(task, "shard_dim", None),
                    _attr(mapping, "shard_dim", None),
                    1 if len(expert_shape) >= 2 and "down_proj" in hf_param else 0,
                )
            )
        return (
            _OutputDesc(
                task_index=task_index,
                output_index=0,
                hf_name=hf_param,
                shape=tuple(shape),
                dtype=dtype,
                mapping_type=mapping_type,
                kind=kind,
                full_send_reason=None,
                params=params,
                grouped=True,
            ),
        )
    if kind == "truncated_vocab":
        org_vocab_size = _first_not_none(
            geometry.vocab_size,
            _attr(task, "org_vocab_size", None),
            _attr(mapping, "org_vocab_size", None),
        )
        tp_size = _mapping_rank(mapping, task, "tp_size")
        tp_rank = _mapping_rank(mapping, task, "tp_rank")
        if (
            not isinstance(hf_param, str)
            or org_vocab_size is None
            or len(local_shape) != 2
            or tp_size <= 0
        ):
            return static_outputs(
                task=task,
                mapping=mapping,
                task_index=task_index,
                reason=FullSendReason.VOCAB_TRUNCATION_UNKNOWN,
                geometry=geometry,
                local_shape=local_shape,
                dtype=dtype,
                mapping_type=mapping_type,
            )
        padded_vocab_size = local_shape[0] * tp_size
        return (
            _OutputDesc(
                task_index=task_index,
                output_index=0,
                hf_name=hf_param,
                shape=(int(org_vocab_size), local_shape[1]),
                dtype=dtype,
                mapping_type=mapping_type,
                kind="truncated_vocab",
                full_send_reason=None,
                params={
                    "org_vocab_size": int(org_vocab_size),
                    "hidden_size": local_shape[1],
                    "padded_vocab_size": padded_vocab_size,
                    "tp_rank": tp_rank,
                    "tp_size": tp_size,
                },
            ),
        )
    return static_outputs(
        task=task,
        mapping=mapping,
        task_index=task_index,
        reason=FullSendReason.UNSUPPORTED_MAPPING,
        geometry=geometry,
        local_shape=local_shape,
        dtype=dtype,
        mapping_type=mapping_type,
    )


def _is_vocab_output(name: str) -> bool:
    return name.endswith(
        (
            "embed_tokens.weight",
            "word_embeddings.weight",
            "lm_head.weight",
            "head.weight",
        )
    )


def _build_regions(desc: _OutputDesc, rank: int, coords: ParallelCoords) -> tuple[BitRegion, ...]:
    kind = desc.kind
    params = desc.params
    if kind in ("direct", "replicated"):
        numel = math.prod(desc.shape)
        owner_pp = params.get("owner_pp_rank")
        owner = ReplicatedOwner(
            tp_rank=int(params.get("owner_tp_rank", 0)),
            pp_rank=coords.pp_rank if owner_pp is None else int(owner_pp),
        )
        return replicated_regions(
            rank,
            0,
            numel,
            coords=coords,
            owner=owner,
            local_range=(0, numel),
        )
    if kind in ("column", "row"):
        return sharded_regions(
            rank,
            0,
            desc.shape,
            int(params["shard_dim"]),
            int(params["tp_rank"]),
            int(params["tp_size"]),
        )
    if kind == "qkv":
        q_regions, k_regions, v_regions = qkv_regions(
            rank=rank,
            local_bit_offset=0,
            tp_rank=int(params["tp_rank"]),
            tp_size=int(params["tp_size"]),
            num_heads=int(params["num_heads"]),
            num_query_groups=int(params["num_query_groups"]),
            head_size=int(params["head_size"]),
            hidden_size=int(params["hidden_size"]),
            output_gate=bool(params["output_gate"]),
            is_bias=bool(params["is_bias"]),
        )
        return (q_regions, k_regions, v_regions)[desc.output_index]
    if kind == "gated_mlp":
        gate_regions, up_regions = gated_mlp_regions(
            rank=rank,
            local_bit_offset=0,
            gate_shape=params["gate_shape"],
            up_shape=params["up_shape"],
            tp_rank=int(params["tp_rank"]),
            tp_size=int(params["tp_size"]),
        )
        return (gate_regions, up_regions)[desc.output_index]
    if kind == "fused_gated_expert":
        return fused_gated_expert_regions(
            rank=rank,
            local_bit_offset=0,
            num_experts=int(params["num_experts"]),
            intermediate_size=int(params["intermediate_size"]),
            hidden_size=int(params["hidden_size"]),
            ep_rank=int(params["ep_rank"]),
            ep_size=int(params["ep_size"]),
            etp_rank=int(params["etp_rank"]),
            etp_size=int(params["etp_size"]),
            local_expert_id=int(params["local_expert_id"]),
        )
    if kind == "fused_expert":
        return fused_expert_regions(
            rank=rank,
            local_bit_offset=0,
            num_experts=int(params["num_experts"]),
            expert_shape=params["expert_shape"],
            ep_rank=int(params["ep_rank"]),
            ep_size=int(params["ep_size"]),
            etp_rank=int(params["etp_rank"]),
            etp_size=int(params["etp_size"]),
            local_expert_id=int(params["local_expert_id"]),
            shard_dim=int(params["shard_dim"]),
        )
    if kind == "truncated_vocab":
        return truncated_vocab_regions(
            rank=rank,
            local_bit_offset=0,
            org_vocab_size=int(params["org_vocab_size"]),
            hidden_size=int(params["hidden_size"]),
            tp_rank=int(params["tp_rank"]),
            tp_size=int(params["tp_size"]),
            padded_vocab_size=int(params["padded_vocab_size"]),
        )
    return ()


@dataclass(frozen=True)
class TaskOutputContribution:
    """One final HF output as seen from one training rank."""

    position: tuple[int, int]
    hf_name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    mapping_type: str
    kind: str
    full_send_reason: Optional[FullSendReason]
    regions: tuple[BitRegion, ...] = ()


def build_local_task_contributions(
    tasks: Sequence[Any],
    geometry: ModelGeometry,
    *,
    rank: int,
    coords: ParallelCoords,
    bindings_by_task: Mapping[int, LocalBitBinding],
    static_excluded: Sequence[str] = (),
    checkpoint_header: Any = None,
    static_full_reason: Optional[FullSendReason] = None,
) -> tuple[TaskOutputContribution, ...]:
    """Build one rank's contribution entries for every final HF output.

    Every rank passes the same task list, so the output order and metadata are
    identical across ranks; only ``regions`` (from this rank's bindings)
    differ.  Grouped-expert tasks sharing an HF output collapse into one entry
    emitted at the last contributing task position, matching Bridge's grouped
    export.
    """
    excluded = set(static_excluded)
    grouped: dict[tuple[str, str], list[_OutputDesc]] = {}
    ungrouped: dict[tuple[int, int], _OutputDesc] = {}
    for task_index, task in enumerate(tasks):
        for desc in describe_task_outputs(
            task, geometry, task_index, checkpoint_header=checkpoint_header
        ):
            if desc.hf_name in excluded:
                continue
            if desc.grouped:
                grouped.setdefault((desc.kind, desc.hf_name), []).append(desc)
            else:
                key = (task_index, desc.output_index)
                if key in ungrouped:
                    raise ContributionError(
                        f"duplicate output key {key} for {desc.hf_name!r}"
                    )
                ungrouped[key] = desc

    entries: list[TaskOutputContribution] = []
    for desc in ungrouped.values():
        position = (desc.task_index, desc.output_index)
        regions = _local_regions_for_desc(
            desc, rank, coords, bindings_by_task.get(desc.task_index)
        )
        entries.append(_make_contribution(position, desc, regions))
    for (kind, hf_name), members in grouped.items():
        first = members[0]
        for member in members[1:]:
            if (
                member.shape != first.shape
                or member.dtype != first.dtype
                or member.mapping_type != first.mapping_type
                or member.full_send_reason != first.full_send_reason
            ):
                raise ContributionError(
                    f"grouped output {hf_name!r} metadata mismatch across tasks"
                )
        emission_task = max(member.task_index for member in members)
        regions: list[BitRegion] = []
        for member in members:
            regions.extend(
                _local_regions_for_desc(
                    member,
                    rank,
                    coords,
                    bindings_by_task.get(member.task_index),
                )
            )
        entries.append(
            _make_contribution((emission_task, 0), first, tuple(regions))
        )
    entries.sort(key=lambda item: item.position)
    if static_full_reason is not None:
        entries = [
            replace(
                entry,
                full_send_reason=entry.full_send_reason or static_full_reason,
                regions=(),
            )
            for entry in entries
        ]
    return tuple(entries)


def _local_regions_for_desc(
    desc: _OutputDesc,
    rank: int,
    coords: ParallelCoords,
    binding: Optional[LocalBitBinding],
) -> tuple[BitRegion, ...]:
    if desc.full_send_reason is not None or binding is None:
        return ()
    start, end = binding.param_range
    if start < 0 or end < start:
        raise ContributionError(
            f"invalid local param range {binding.param_range} for {desc.hf_name!r}"
        )
    if end == start:
        return ()
    base = _build_regions(desc, rank, coords)
    if not base:
        return ()
    return restrict_regions_to_local_range(
        base,
        start,
        end,
        new_local_base=binding.local_bit_start,
    )


def _make_contribution(
    position: tuple[int, int],
    desc: _OutputDesc,
    regions: tuple[BitRegion, ...],
) -> TaskOutputContribution:
    return TaskOutputContribution(
        position=position,
        hf_name=desc.hf_name,
        shape=tuple(int(d) for d in desc.shape),
        dtype=desc.dtype,
        mapping_type=desc.mapping_type,
        kind=desc.kind,
        full_send_reason=desc.full_send_reason,
        regions=tuple(regions),
    )


@dataclass(frozen=True)
class ContributionBuildResult:
    table: ContributionTable
    mapping_types: tuple[str, ...]
    groups: tuple[DependencyGroup, ...]
    receiver_rules: Optional[ReceiverRules] = None


def combine_rank_contributions(
    contributions_by_rank: Mapping[int, Sequence[TaskOutputContribution]],
    *,
    local_bit_lengths: Mapping[int, int],
    local_valid_ranges: Mapping[int, Sequence[tuple[int, int]]],
    receiver_rules: Optional[ReceiverRules] = None,
) -> ContributionBuildResult:
    """Merge all ranks' task contributions into one validated table."""
    if local_valid_ranges is None:
        raise ValueError("local_valid_ranges is required")
    if local_bit_lengths is None:
        raise ValueError("local_bit_lengths is required")
    if not contributions_by_rank:
        raise ContributionError("no rank contributions supplied")
    rank_order = sorted(contributions_by_rank)
    reference_rank = rank_order[0]
    reference = list(contributions_by_rank[reference_rank])
    reference_signature = [
        (c.position, c.hf_name, c.shape, c.dtype, c.mapping_type, c.full_send_reason)
        for c in reference
    ]
    for rank in rank_order[1:]:
        other = list(contributions_by_rank[rank])
        if len(other) != len(reference):
            raise ContributionError(
                f"rank {rank} contributes {len(other)} outputs, rank "
                f"{reference_rank} contributes {len(reference)}"
            )
        for left, right in zip(reference, other):
            if (
                left.position != right.position
                or left.hf_name != right.hf_name
                or left.shape != right.shape
                or left.dtype != right.dtype
                or left.mapping_type != right.mapping_type
                or left.full_send_reason != right.full_send_reason
            ):
                raise ContributionError(
                    f"output metadata differs between ranks {reference_rank} and {rank}: "
                    f"{left.hf_name!r} vs {right.hf_name!r}"
                )
    builder = ContributionTableBuilder()
    tensor_ids: list[int] = []
    for entry in reference:
        tid = builder.add_tensor(
            entry.hf_name,
            entry.shape,
            entry.dtype,
            full_send_reason=entry.full_send_reason,
        )
        tensor_ids.append(tid)
    receiver_groups: tuple[DependencyGroup, ...] = ()
    if receiver_rules is not None:
        receiver_groups = apply_receiver_rules(builder, receiver_rules)
    for rank in rank_order:
        for entry, tid in zip(contributions_by_rank[rank], tensor_ids):
            if receiver_rules is not None and not builder._specs[tid].countable:
                continue
            if entry.regions:
                builder.add_regions(tid, entry.regions)
    table = builder.build(
        local_bit_lengths={int(k): int(v) for k, v in local_bit_lengths.items()},
        local_valid_ranges={
            int(k): tuple((int(a), int(b)) for a, b in v)
            for k, v in local_valid_ranges.items()
        },
    )
    return ContributionBuildResult(
        table=table,
        mapping_types=tuple(entry.mapping_type for entry in reference),
        groups=groups_from_table(table),
        receiver_rules=receiver_rules,
    )


@dataclass(frozen=True)
class RankContributionInput:
    rank: int
    contributions: tuple[TaskOutputContribution, ...]
    local_bit_length: int
    local_valid_ranges: tuple[tuple[int, int], ...]


def build_table_collectively(
    tasks: Sequence[Any],
    geometry: ModelGeometry,
    *,
    rank: int,
    world_size: int,
    group,
    bindings_by_task: Mapping[int, LocalBitBinding],
    coords: ParallelCoords,
    local_bit_length: int,
    local_valid_ranges: Sequence[tuple[int, int]],
    receiver_rules: Optional[ReceiverRules] = None,
    static_excluded: Sequence[str] = (),
    checkpoint_header: Any = None,
    static_full_reason: Optional[FullSendReason] = None,
) -> ContributionBuildResult:
    """Exchange per-rank contributions on ``group`` and build an identical table.

    Every training rank must call this in the same order.  ``group=None`` means
    the default training process group.
    """
    local_contributions = build_local_task_contributions(
        tasks,
        geometry,
        rank=rank,
        coords=coords,
        bindings_by_task=bindings_by_task,
        static_excluded=static_excluded,
        checkpoint_header=checkpoint_header,
        static_full_reason=static_full_reason,
    )
    payload = RankContributionInput(
        rank=rank,
        contributions=local_contributions,
        local_bit_length=int(local_bit_length),
        local_valid_ranges=tuple(
            (int(start), int(end)) for start, end in local_valid_ranges
        ),
    )
    if world_size <= 1:
        gathered = [payload]
    else:
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(
                "collective contribution-table build requires initialized dist"
            )
        gathered = [None] * world_size
        dist.all_gather_object(gathered, payload, group=group)
    by_rank: dict[int, Sequence[TaskOutputContribution]] = {}
    bit_lengths: dict[int, int] = {}
    valid_ranges: dict[int, tuple[tuple[int, int], ...]] = {}
    for item in gathered:
        if item is None:
            raise ContributionError("missing rank contribution payload")
        by_rank[item.rank] = item.contributions
        bit_lengths[item.rank] = item.local_bit_length
        valid_ranges[item.rank] = item.local_valid_ranges
    return combine_rank_contributions(
        by_rank,
        local_bit_lengths=bit_lengths,
        local_valid_ranges=valid_ranges,
        receiver_rules=receiver_rules,
    )


def probe_unknown_mapping_outputs(
    tasks: Sequence[Any],
    geometry: ModelGeometry,
    checkpoint_header: Any,
) -> None:
    """Raise MappingShapeUnavailable if any static-FULL output lacks header metadata."""
    for task_index, task in enumerate(tasks):
        describe_task_outputs(
            task, geometry, task_index, checkpoint_header=checkpoint_header
        )


def build_table_or_fallback(
    tasks: Sequence[Any],
    geometry: ModelGeometry,
    *,
    rank: int,
    world_size: int,
    group,
    bindings_by_task: Mapping[int, LocalBitBinding],
    coords: ParallelCoords,
    local_bit_length: int,
    local_valid_ranges: Sequence[tuple[int, int]],
    receiver_rules: Optional[ReceiverRules] = None,
    static_excluded: Sequence[str] = (),
    checkpoint_header: Any = None,
    static_full_reason: Optional[FullSendReason] = None,
) -> tuple[Optional[ContributionBuildResult], Optional[str]]:
    """Collective table build that turns unknown-mapping header failures into
    a consistent fallback signal on every training rank."""
    error: Optional[str] = None
    payload: Optional[RankContributionInput] = None
    try:
        local_contributions = build_local_task_contributions(
            tasks,
            geometry,
            rank=rank,
            coords=coords,
            bindings_by_task=bindings_by_task,
            static_excluded=static_excluded,
            checkpoint_header=checkpoint_header,
            static_full_reason=static_full_reason,
        )
        payload = RankContributionInput(
            rank=rank,
            contributions=local_contributions,
            local_bit_length=int(local_bit_length),
            local_valid_ranges=tuple(
                (int(start), int(end)) for start, end in local_valid_ranges
            ),
        )
    except (MappingShapeUnavailable, CheckpointHeaderError) as exc:
        error = str(exc)
    if world_size <= 1:
        gathered = [{"error": error, "payload": payload}]
    else:
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(
                "collective contribution-table build requires initialized dist"
            )
        gathered = [None] * world_size
        dist.all_gather_object(
            gathered, {"error": error, "payload": payload}, group=group
        )
    errors = [
        f"rank{index}: {item['error']}"
        for index, item in enumerate(gathered)
        if item is not None and item.get("error")
    ]
    if errors:
        return None, "; ".join(errors)
    by_rank: dict[int, Sequence[TaskOutputContribution]] = {}
    bit_lengths: dict[int, int] = {}
    valid_ranges: dict[int, tuple[tuple[int, int], ...]] = {}
    for item in gathered:
        if item is None or item.get("payload") is None:
            return None, "missing contribution payload"
        contribution = item["payload"]
        by_rank[contribution.rank] = contribution.contributions
        bit_lengths[contribution.rank] = contribution.local_bit_length
        valid_ranges[contribution.rank] = contribution.local_valid_ranges
    return (
        combine_rank_contributions(
            by_rank,
            local_bit_lengths=bit_lengths,
            local_valid_ranges=valid_ranges,
            receiver_rules=receiver_rules,
        ),
        None,
    )


# ---------------------------------------------------------------------------
# Report structures and round helpers
# ---------------------------------------------------------------------------


def rules_force_full_reason(
    previous_digest: str,
    new_digest: str,
    base_reason: Optional[FullSendReason] = None,
) -> Optional[FullSendReason]:
    """Force FULL for the round in which receiver rules changed."""
    if new_digest != previous_digest and (previous_digest or new_digest):
        return base_reason or FullSendReason.RECEIVER_RULES_CHANGED
    return base_reason


def _plan_counts(plan: Optional[Plan]) -> tuple[int, int, int]:
    if plan is None:
        return 0, 0, 0
    encodings = plan.encodings
    skip = sum(1 for enc in encodings if enc is TensorEncoding.SKIP)
    delta = sum(1 for enc in encodings if enc is TensorEncoding.DELTA)
    full = sum(1 for enc in encodings if enc is TensorEncoding.FULL)
    return skip, delta, full


def _populate_table_report(
    report: WeightSyncReport,
    table: ContributionTable,
    plan: Optional[Plan],
    mapping_types: Sequence[str],
) -> None:
    skip, delta, full = _plan_counts(plan)
    report.planned_skip = skip
    report.planned_delta = delta
    report.planned_full = full
    total_elements = 0
    changed_count = 0
    reason_counts: dict[str, int] = {}
    groups: dict[str, dict[str, int]] = {}
    for index, spec in enumerate(table.tensors):
        numel = int(spec.numel)
        changed = 0
        if plan is not None:
            encoding = plan.encoding_for(index)
            changed = int(plan.changed_counts[index]) if encoding is not TensorEncoding.FULL else 0
            reason = plan.reason_for(index)
            if reason is not None:
                reason_counts[reason.name] = reason_counts.get(reason.name, 0) + 1
        else:
            encoding = TensorEncoding.FULL
            reason = spec.full_send_reason
            if reason is not None:
                reason_counts[reason.name] = reason_counts.get(reason.name, 0) + 1
        total_elements += numel
        changed_count += changed
        label = mapping_types[index] if index < len(mapping_types) else "unknown"
        item = groups.setdefault(
            label,
            {
                "tensors": 0,
                "skip_tensors": 0,
                "delta_tensors": 0,
                "full_tensors": 0,
                "total_elements": 0,
                "changed_count": 0,
            },
        )
        item["tensors"] += 1
        item["total_elements"] += numel
        item["changed_count"] += changed
        if encoding is TensorEncoding.SKIP:
            item["skip_tensors"] += 1
        elif encoding is TensorEncoding.DELTA:
            item["delta_tensors"] += 1
        else:
            item["full_tensors"] += 1
    report.total_elements = total_elements
    report.changed_count = changed_count
    report.full_reason_counts = reason_counts
    report.group_stats = groups
    if plan is not None:
        reasons = [r for r in plan.reasons if r is not None]
        if reasons:
            report.full_send_reason = reasons[0]


def build_full_plan(
    table: ContributionTable,
    meta,
    *,
    reason: Optional[FullSendReason] = None,
    groups: Optional[Sequence[DependencyGroup]] = None,
) -> Plan:
    """Plan with every tensor FULL (and every fixed-FULL reason preserved)."""
    counts = [0] * table.tensor_count
    flags = [True] * table.tensor_count
    plan = build_plan(
        table,
        counts,
        flags,
        groups=groups,
        dense_fallback_byte_ratio=0.0,
        table_epoch=int(_attr(meta, "table_epoch", 0) or 0),
        attempt_id=int(_attr(meta, "attempt_id", 0) or 0),
        base_version=int(_attr(meta, "base_version", 0) or 0),
        default_flag_reason=reason or FullSendReason.MANDATORY_RELOAD,
    )
    # Static non-countable tensors keep their own reason from build_plan.
    return plan


def build_delta_plan(
    table: ContributionTable,
    tracker: Optional[DeltaBitmapTracker],
    meta,
    *,
    rank: int,
    group=None,
    dense_fallback_byte_ratio: float = 0.8,
    groups: Optional[Sequence[DependencyGroup]] = None,
    force_full_reason: Optional[FullSendReason] = None,
) -> Plan:
    """Reduce local changed counts and finalize the round plan."""
    if force_full_reason is not None or tracker is None:
        return build_full_plan(
            table,
            meta,
            reason=force_full_reason or FullSendReason.TRACKER_UNAVAILABLE,
            groups=groups,
        )
    local_counts = count_local_changes(table, rank, tracker.rank_bitmap)
    local_flags = torch.zeros(table.tensor_count, dtype=torch.bool)
    local_invalid = bool(tracker.round_invalidated) or bool(
        getattr(tracker, "fallback_shard_ids", ())
    )
    decision = all_reduce_decision_inputs(
        table,
        local_counts,
        local_flags,
        local_invalid,
        group=group,
        device=local_counts.device,
    )
    return build_plan(
        table,
        decision.changed_counts,
        decision.full_flags,
        round_invalidated=decision.round_invalidated,
        dense_fallback_byte_ratio=dense_fallback_byte_ratio,
        groups=groups,
        table_epoch=int(_attr(meta, "table_epoch", 0) or 0),
        attempt_id=int(_attr(meta, "attempt_id", 0) or 0),
        base_version=int(_attr(meta, "base_version", 0) or 0),
    )


def table_manifest_entries(table: ContributionTable) -> tuple[ManifestEntry, ...]:
    entries = tuple(
        ManifestEntry(
            tensor_id=spec.tensor_id,
            hf_name=spec.hf_name,
            shape=tuple(spec.shape),
            dtype=str(spec.dtype),
        )
        for spec in table.tensors
    )
    validate_manifest_entries(entries)
    return entries


def build_round_control(
    table: ContributionTable,
    plan: Plan,
    meta,
    *,
    receiver_rules_digest: str = "",
) -> RoundControl:
    entries = table_manifest_entries(table)
    raw_sync = _attr(meta, "sync_mode", SyncMode.FULL)
    if isinstance(raw_sync, SyncMode):
        sync_mode = raw_sync
    else:
        sync_mode = SyncMode(str(raw_sync).lower().split(".")[-1])
    return RoundControl(
        sync_mode=sync_mode,
        protocol_version=int(_attr(meta, "protocol_version", PROTOCOL_VERSION)),
        delta_enabled=bool(_attr(meta, "delta_enabled", False)),
        table_epoch=int(_attr(meta, "table_epoch", 0) or 0),
        attempt_id=int(_attr(meta, "attempt_id", 0) or 0),
        base_version=int(_attr(meta, "base_version", 0) or 0),
        target_version=int(_attr(meta, "target_version", 0) or 0),
        group_epoch=int(_attr(meta, "group_epoch", 0) or 0),
        manifest=list(entries),
        manifest_digest=manifest_digest(entries),
        plan=plan.encodings_bytes() if sync_mode is SyncMode.DELTA else b"",
        tensor_count=table.tensor_count,
        receiver_rules_digest=receiver_rules_digest,
        audit=bool(_attr(meta, "audit", False)),
    )


class _SegmentTimer:
    """Measure overlapping phase durations independently (never summed)."""

    def __init__(self) -> None:
        self.segments: dict[str, float] = {}

    def run(self, name: str, fn: Callable[[], Any]) -> Any:
        cuda = torch.cuda.is_available()
        if cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            try:
                return fn()
            finally:
                end_event.record()
                end_event.synchronize()
                self.segments[name] = self.segments.get(name, 0.0) + (
                    start_event.elapsed_time(end_event) / 1000.0
                )
        start = time.perf_counter()
        try:
            return fn()
        finally:
            self.segments[name] = self.segments.get(name, 0.0) + (
                time.perf_counter() - start
            )


def _reset_peak_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _peak_memory_bytes() -> int:
    if torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return 0


def _fill_channel_stats(
    report: WeightSyncReport,
    channel,
    *,
    is_broadcast_source: bool,
) -> None:
    stats = channel.get_byte_stats()
    report.full_bytes_sent = int(stats.full_bytes)
    report.delta_bytes_sent = int(stats.delta_bytes)
    report.metadata_bytes = int(stats.metadata_bytes)
    report.control_bytes = int(stats.control_bytes)
    report.frames = int(stats.frames)
    if is_broadcast_source:
        report.payload_bytes_sent = int(stats.total_payload_bytes)
        report.bucket_only_payload_bytes = 0
    else:
        report.payload_bytes_sent = 0
        report.bucket_only_payload_bytes = int(stats.total_payload_bytes)
        report.full_bytes_sent = 0
        report.delta_bytes_sent = 0


def run_legacy_full_round(
    export_fn: Callable[[], Iterable[tuple[str, torch.Tensor]]],
    channel,
    meta,
    *,
    is_broadcast_source: bool,
    source_only: bool,
    full_send_reason: Optional[FullSendReason] = None,
) -> tuple[WeightSyncReport, set[str]]:
    """Mode A legacy path or mode B source-only full round (legacy frames)."""
    timer = _SegmentTimer()
    raw_mode = _attr(meta, "mode", TransferMode.A)
    if isinstance(raw_mode, TransferMode):
        mode_enum = raw_mode
    else:
        mode_enum = TransferMode(str(raw_mode).upper())
    report = WeightSyncReport(
        rank=int(_attr(meta, "rank", 0) or 0),
        is_broadcast_source=bool(is_broadcast_source),
        mode=mode_enum,
        sync_mode=SyncMode.FULL,
        protocol_version=int(_attr(meta, "protocol_version", 1)),
        attempt_id=int(_attr(meta, "attempt_id", 0) or 0),
        base_version=int(_attr(meta, "base_version", 0) or 0),
        target_version=int(_attr(meta, "target_version", 0) or 0),
        table_epoch=int(_attr(meta, "table_epoch", 0) or 0),
        group_epoch=int(_attr(meta, "group_epoch", 0) or 0),
        full_send_reason=full_send_reason or FullSendReason.DELTA_DISABLED,
    )
    _reset_peak_memory()
    names: set[str] = set()

    def send_all():
        hf_weights = export_fn()
        for name, tensor in hf_weights:
            names.add(name)
            if not source_only or is_broadcast_source:
                channel.send((name, tensor))
        if not source_only or is_broadcast_source:
            channel.send(None, flush=True)

    timer.run("sync_send", send_all)
    report.planned_full = len(names)
    report.segment_seconds = dict(timer.segments)
    report.segment_seconds.setdefault("delta_hook", 0.0)
    _fill_channel_stats(report, channel, is_broadcast_source=is_broadcast_source)
    report.memory_peak_bytes = _peak_memory_bytes()
    return report, names


def run_packed_round(
    export_fn: Callable[[], Iterable[tuple[str, torch.Tensor]]],
    table: ContributionTable,
    plan: Plan,
    tracker: Optional[DeltaBitmapTracker],
    channel,
    control: RoundControl,
    *,
    rank: int,
    world_size: int,
    reorder_rank: int = 0,
    group=None,
    is_broadcast_source: bool,
    mapping_types: Sequence[str],
    window_bytes: Optional[int] = None,
    tile_bits: Optional[int] = None,
) -> tuple[WeightSyncReport, PackStats, set[str]]:
    """Mode C round: decision -> streaming reorder -> packer -> channel."""
    from coda.delta_sync.pack import DEFAULT_TILE_BITS, DEFAULT_WINDOW_BYTES

    timer = _SegmentTimer()
    report = WeightSyncReport(
        rank=rank,
        is_broadcast_source=bool(is_broadcast_source),
        mode=TransferMode.C,
        sync_mode=control.sync_mode,
        protocol_version=control.protocol_version,
        attempt_id=control.attempt_id,
        base_version=control.base_version,
        target_version=control.target_version,
        table_epoch=control.table_epoch,
        group_epoch=control.group_epoch,
        audit_round=bool(getattr(control, "audit", False)),
        receiver_rules_digest=control.receiver_rules_digest,
    )
    _reset_peak_memory()
    _populate_table_report(report, table, plan, mapping_types)
    stats = PackStats()
    names: set[str] = set()
    local_bitmap = (
        tracker.rank_bitmap
        if tracker is not None
        else torch.zeros(1, dtype=torch.uint8)
    )
    source = StreamingBitmapSource(
        table,
        plan,
        local_bitmap,
        rank=rank,
        world_size=world_size,
        reorder_rank=reorder_rank,
        group=group,
        window_bytes=window_bytes or DEFAULT_WINDOW_BYTES,
        tile_bits=tile_bits or DEFAULT_TILE_BITS,
    )
    packer = StreamingWeightPacker(
        table,
        plan,
        source,
        channel,
        broadcast_source=is_broadcast_source,
        control=control,
    )

    def export_stream():
        for name, tensor in export_fn():
            names.add(name)
            yield name, tensor

    def run_pack():
        nonlocal stats
        stats = packer.run(export_stream())

    timer.run("sync_send", run_pack)
    report.segment_seconds.update(packer.segment_seconds)
    if tracker is not None and hasattr(tracker, "consume_hook_seconds"):
        report.segment_seconds["delta_hook"] = tracker.consume_hook_seconds()
    else:
        report.segment_seconds.setdefault("delta_hook", 0.0)
    reports: list[RolloutRankReport] = []
    if hasattr(channel, "exchange_rollout_reports"):
        reports = channel.exchange_rollout_reports(None)
    if is_broadcast_source:
        report.rollout_reports = list(reports)
        channel_world = int(getattr(channel, "world_size", world_size))
        validation = validate_rollout_reports(
            reports,
            expected_ranks=range(world_size, channel_world),
            attempt_id=control.attempt_id,
            target_version=control.target_version,
            sync_mode=control.sync_mode,
            require_rules_for_full=(control.sync_mode is SyncMode.FULL),
            require_audit=bool(getattr(control, "audit", False)),
        )
        if not validation.ok:
            report.receiver_failure = validation.error
            report.receiver_failed_ranks = validation.failed_ranks
    report.planned_skip = stats.skip_tensors
    report.planned_delta = stats.delta_tensors
    report.planned_full = stats.full_tensors
    _fill_channel_stats(report, channel, is_broadcast_source=is_broadcast_source)
    report.segment_seconds.update(timer.segments)
    report.memory_peak_bytes = _peak_memory_bytes()
    report.success = bool(report.train_success and not report.receiver_failure)
    return report, stats, names
