"""Bridge conversion-task adapter and contribution-table construction."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional, Sequence

import torch

from coda.delta_sync.config import parse_delta_sync_config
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
    gdn_conv1d_regions,
    gdn_linear_regions,
    gdn_linear_separate_regions,
    qkv_hf_shapes,
    qkv_regions,
    replicated_regions,
    restrict_regions_to_local_range,
    sharded_regions,
    truncated_vocab_regions,
)
from coda.delta_sync.plan import DependencyGroup, groups_from_table
from coda.delta_sync.receiver_rules import ReceiverRules, apply_receiver_rules
from coda.delta_sync.reports import WeightSyncCapability
from coda.delta_sync.safetensors_header import (
    CheckpointHeaderError,
    MappingShapeUnavailable,
)
from coda.delta_sync.tracker_attach import (
    LocalBitBinding,
    _attr,
    _first_not_none,
)
from coda.delta_sync.types import FullSendReason
from coda.transfer_mesh.protocol import TransferMode

logger = logging.getLogger(__name__)


def select_weight_sync_capability(
    config: Any,
    tasks: Sequence[Any],
    geometry: ModelGeometry,
    checkpoint_header: Any,
) -> WeightSyncCapability:
    """Mode C capability: unknown-mapping header failure falls back to whole-run A."""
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
            mode=TransferMode.A,
            full_send_reason=FullSendReason.UNSUPPORTED_MAPPING,
            detail=str(exc),
        )
    return WeightSyncCapability(mode=TransferMode.C)


def resolve_global_weight_sync_mode(
    configured_mode: TransferMode,
    capabilities: Sequence[WeightSyncCapability],
) -> WeightSyncCapability:
    """All training ranks must agree; any mode-C rank falling back forces A."""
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
            mode=TransferMode.A,
            full_send_reason=reason,
            detail="; ".join(cap.detail for cap in fallback if cap.detail),
        )
    return WeightSyncCapability(mode=TransferMode.C)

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
        nested = _attr(config, "text_config", None)
        if nested is not None and not isinstance(nested, Mapping):
            config = nested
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
                _attr(config, "n_routed_experts", None),
                0,
            )
        )
        output_gate = bool(
            _first_not_none(
                _attr(config, "attention_output_gate", None),
                _attr(config, "attn_output_gate", None),
                False,
            )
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
    "GDNLinearMappingSeparate": "gdn_linear_separate",
    "GDNLinearMapping": "gdn_linear",
    "GDNConv1dMapping": "gdn_conv1d",
}

_GROUPED_KINDS = frozenset({"fused_gated_expert", "fused_expert"})


_AUTO_DETECTED_KINDS = {
    "column": "column",
    "row": "row",
    "replicated": "replicated",
}


def _mapping_kind(mapping: Any, task: Any = None) -> str:
    override = _attr(mapping, "mapping_kind", None)
    if override:
        return str(override)
    name = type(mapping).__name__
    if name.endswith("Reference"):
        name = name[: -len("Reference")]
    if name == "_LooseGatedMLPMapping":
        name = "GatedMLPMapping"
    if name == "_ReplicatedOptional":
        name = "ReplicatedMapping"
    if name == "_AutoOptional":
        name = "AutoMapping"
    if name == "_HCAlphaSecondaryMapping":
        # Bridge returns {} on export; primary _HCAlphaMapping emits the tensor.
        return "no_output"
    if name == "AutoMapping":
        inner = _first_not_none(
            _attr(mapping, "_mapping", None),
            _attr(mapping, "_detected_type", None),
        )
        if inner is None:
            # AutoMapping detects lazily on first export; before that, ask the
            # mapping's pure detection helper about this rank's module.  Do not
            # write the result back onto the mapping (Bridge owns its state).
            # With PP > 1 only the owning stage has a module, so ranks could
            # disagree; keep the whole output static FULL instead.
            pp_size = _attr(mapping, "pp_size", None)
            if isinstance(pp_size, int) and pp_size > 1:
                return "unsupported"
            module = _attr(task, "megatron_module", None)
            detect = _attr(mapping, "_detect_parallelism_type", None)
            if module is None or not callable(detect):
                return "unsupported"
            try:
                detected = detect(module)
            except (ValueError, AttributeError, TypeError):
                return "unsupported"
            return _AUTO_DETECTED_KINDS.get(detected, "unsupported")
        name = inner if isinstance(inner, str) else type(inner).__name__
        if name.endswith("Reference"):
            name = name[: -len("Reference")]
        if name in _AUTO_DETECTED_KINDS:
            return _AUTO_DETECTED_KINDS[name]
    return _MAPPING_KINDS.get(name, "unsupported")


def _mapping_rank(mapping: Any, task: Any, name: str) -> int:
    value = _mapping_rank_optional(mapping, task, name)
    if value is None:
        raise AttributeError(
            f"mapping {type(mapping).__name__} has no {name} attribute"
        )
    return int(value)


def _mapping_rank_optional(mapping: Any, task: Any, name: str) -> Optional[int]:
    """Read a rank/size attribute from task, mapping, or AutoMapping delegate."""
    candidates = [task, mapping, _attr(mapping, "_mapping", None)]
    for obj in candidates:
        if obj is None:
            continue
        try:
            value = _attr(obj, name, None)
        except (AttributeError, ValueError, RuntimeError, TypeError):
            continue
        if value is not None:
            return int(value)
    return None


def _mapping_is_expert(mapping: Any) -> bool:
    """Whether Bridge treats this mapping as an expert-parallel mapping."""
    value = _attr(mapping, "is_expert", None)
    if value is not None:
        return bool(value)
    inner = _attr(mapping, "_mapping", None)
    if inner is not None:
        value = _attr(inner, "is_expert", None)
        if value is not None:
            return bool(value)
    megatron_param = str(_attr(mapping, "megatron_param", "") or "")
    return ".experts.linear_fc" in megatron_param or ".experts.local_experts." in megatron_param


def _replace_expert_id(name: str, expert_id: int) -> Optional[str]:
    """Mirror Bridge gather_from_ep_ranks' experts.<id> substitution."""
    new_name, count = re.subn(r"experts\.(\d+)", f"experts.{expert_id}", str(name))
    return new_name if count else None


def _gdn_config_dims(mapping: Any, task: Any) -> Optional[dict]:
    """GDN layout dims from Bridge's Megatron TransformerConfig on this rank."""
    module = _attr(task, "megatron_module", None)
    get_config = _attr(mapping, "_get_config", None)
    if module is None or not callable(get_config):
        return None
    try:
        config = get_config(module)
        hidden_size = int(_attr(config, "hidden_size", 0) or 0)
        key_head_dim = int(_attr(config, "linear_key_head_dim", 0) or 0)
        value_head_dim = int(_attr(config, "linear_value_head_dim", 0) or 0)
        num_key_heads = int(_attr(config, "linear_num_key_heads", 0) or 0)
        num_value_heads = int(_attr(config, "linear_num_value_heads", 0) or 0)
        tp_size = _mapping_rank(mapping, task, "tp_size")
        tp_rank = _mapping_rank(mapping, task, "tp_rank")
    except (ValueError, AttributeError, TypeError):
        return None
    if min(
        hidden_size, key_head_dim, value_head_dim, num_key_heads, num_value_heads, tp_size
    ) <= 0:
        return None
    if not (0 <= tp_rank < tp_size):
        return None
    if (
        num_key_heads % tp_size
        or num_value_heads % tp_size
        or num_value_heads % num_key_heads
    ):
        return None
    return {
        "hidden_size": hidden_size,
        "key_head_dim": key_head_dim,
        "value_head_dim": value_head_dim,
        "num_key_heads": num_key_heads,
        "num_value_heads": num_value_heads,
        "tp_size": tp_size,
        "tp_rank": tp_rank,
    }


def _parse_expert_number(global_param_name: str) -> Optional[int]:
    """Match Bridge extract_expert_number_from_param's three patterns/order."""
    patterns = (
        r"local_experts\.(\d+)",
        r"(?:weight|bias)(\d+)",
        r"experts\.(\d+)",
    )
    for pattern in patterns:
        match = re.search(pattern, str(global_param_name))
        if match:
            return int(match.group(1))
    return None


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


def _expert_common_params(
    mapping: Any,
    task: Any,
    geometry: ModelGeometry,
    global_param: str,
) -> tuple[Optional[dict], Optional[FullSendReason]]:
    """Common EP layout for per-expert Bridge mappings; ETP>1 falls back FULL."""
    ep_size = _mapping_rank_optional(mapping, task, "ep_size")
    ep_rank = _mapping_rank_optional(mapping, task, "ep_rank")
    # Bridge exposes expert TP through tp_size/tp_rank (tp_group returns the
    # ETP group for expert mappings); etp_size/etp_rank may not be defined on
    # every Bridge version, so fall back to tp_* for expert mappings.
    etp_size = _mapping_rank_optional(mapping, task, "etp_size")
    if etp_size is None:
        etp_size = _mapping_rank_optional(mapping, task, "tp_size")
    etp_rank = _mapping_rank_optional(mapping, task, "etp_rank")
    if etp_rank is None:
        etp_rank = _mapping_rank_optional(mapping, task, "tp_rank")
    num_experts = int(
        _first_not_none(_attr(task, "num_experts", None), geometry.num_experts, 0)
    )
    expert_param_name = str(_attr(mapping, "megatron_param", "") or global_param)
    expert_number = _parse_expert_number(expert_param_name)
    if (
        ep_size is None
        or ep_rank is None
        or etp_size is None
        or etp_rank is None
        or ep_size <= 0
        or not (0 <= ep_rank < ep_size)
        or etp_size <= 0
        or not (0 <= etp_rank < etp_size)
        or num_experts <= 0
        or num_experts % ep_size != 0
        or expert_number is None
    ):
        return None, FullSendReason.EP_ORDER_UNKNOWN
    # First EP implementation supports ETP=1 only; ETP>1 is sent static FULL.
    if etp_size != 1 or etp_rank != 0:
        return None, FullSendReason.EP_ORDER_UNKNOWN
    local_experts = num_experts // ep_size
    if local_experts <= 0:
        return None, FullSendReason.EP_ORDER_UNKNOWN
    return {
        "num_experts": num_experts,
        "ep_rank": ep_rank,
        "ep_size": ep_size,
        "etp_rank": etp_rank,
        "etp_size": etp_size,
        "local_expert_id": expert_number % local_experts,
        "local_experts": local_experts,
    }, None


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
    kind = _mapping_kind(mapping, task) if mapping is not None else "unsupported"
    if kind == "no_output":
        return ()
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
    is_expert = _mapping_is_expert(mapping)
    if kind in ("gdn_linear_separate", "gdn_linear"):
        keys = (
            ("qkv", "z", "b", "a")
            if kind == "gdn_linear_separate"
            else ("qkvz", "ba")
        )
        dims = _gdn_config_dims(mapping, task)
        if (
            dims is None
            or not isinstance(hf_param, Mapping)
            or not all(key in hf_param for key in keys)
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
        tp_size = dims["tp_size"]
        qk_dim = dims["key_head_dim"] * dims["num_key_heads"]
        v_dim = dims["value_head_dim"] * dims["num_value_heads"]
        nvh = dims["num_value_heads"]
        hidden = dims["hidden_size"]
        local_rows = (
            2 * (qk_dim // tp_size)
            + 2 * (v_dim // tp_size)
            + 2 * (nvh // tp_size)
        )
        if local_shape != (local_rows, hidden):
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
        if kind == "gdn_linear_separate":
            shapes = (
                (str(hf_param["qkv"]), (2 * qk_dim + v_dim, hidden)),
                (str(hf_param["z"]), (v_dim, hidden)),
                (str(hf_param["b"]), (nvh, hidden)),
                (str(hf_param["a"]), (nvh, hidden)),
            )
        else:
            shapes = (
                (str(hf_param["qkvz"]), (2 * qk_dim + 2 * v_dim, hidden)),
                (str(hf_param["ba"]), (2 * nvh, hidden)),
            )
        return tuple(
            _OutputDesc(
                task_index=task_index,
                output_index=index,
                hf_name=name,
                shape=shape,
                dtype=dtype,
                mapping_type=mapping_type,
                kind=kind,
                full_send_reason=None,
                params=dims,
            )
            for index, (name, shape) in enumerate(shapes)
        )
    if kind == "gdn_conv1d":
        dims = _gdn_config_dims(mapping, task)
        if dims is None or not isinstance(hf_param, str) or not local_shape:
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
        tp_size = dims["tp_size"]
        qk_dim = dims["key_head_dim"] * dims["num_key_heads"]
        v_dim = dims["value_head_dim"] * dims["num_value_heads"]
        local_rows = 2 * (qk_dim // tp_size) + v_dim // tp_size
        if local_shape[0] != local_rows:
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
        params = dict(dims)
        params["tail"] = tuple(local_shape[1:])
        return (
            _OutputDesc(
                task_index=task_index,
                output_index=0,
                hf_name=hf_param,
                shape=(2 * qk_dim + v_dim, *local_shape[1:]),
                dtype=dtype,
                mapping_type=mapping_type,
                kind=kind,
                full_send_reason=None,
                params=params,
            ),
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
        if is_expert and kind == "replicated":
            common, reason = _expert_common_params(mapping, task, geometry, global_param)
            if common is None or not isinstance(hf_param, str):
                return static_outputs(
                    task=task,
                    mapping=mapping,
                    task_index=task_index,
                    reason=reason or FullSendReason.OWNER_UNKNOWN,
                    geometry=geometry,
                    local_shape=local_shape,
                    dtype=dtype,
                    mapping_type=mapping_type,
                )
            descs = []
            for i in range(common["ep_size"]):
                global_id = common["local_expert_id"] + common["local_experts"] * i
                name = _replace_expert_id(hf_param, global_id)
                if name is None:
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
                params = dict(common)
                params.update(
                    {
                        "is_expert": True,
                        "owner_ep_rank": i,
                        "global_expert_id": global_id,
                    }
                )
                descs.append(
                    _OutputDesc(
                        task_index=task_index,
                        output_index=i,
                        hf_name=name,
                        shape=local_shape,
                        dtype=dtype,
                        mapping_type=mapping_type,
                        kind="replicated",
                        full_send_reason=None,
                        params=params,
                    )
                )
            return tuple(descs)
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
        if is_expert:
            common, reason = _expert_common_params(mapping, task, geometry, global_param)
            if common is None:
                return static_outputs(
                    task=task,
                    mapping=mapping,
                    task_index=task_index,
                    reason=reason or FullSendReason.EP_ORDER_UNKNOWN,
                    geometry=geometry,
                    local_shape=local_shape,
                    dtype=dtype,
                    mapping_type=mapping_type,
                )
            descs = []
            expert_replicated = kind == "row" and len(local_shape) == 1
            shard_dim = 0 if kind == "column" else 1
            if not expert_replicated and shard_dim >= len(local_shape):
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
            for i in range(common["ep_size"]):
                global_id = common["local_expert_id"] + common["local_experts"] * i
                name = _replace_expert_id(hf_param, global_id)
                if name is None:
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
                params = dict(common)
                params.update(
                    {
                        "is_expert": True,
                        "owner_ep_rank": i,
                        "global_expert_id": global_id,
                        "shard_dim": shard_dim,
                        "tp_rank": 0,
                        "tp_size": 1,
                    }
                )
                descs.append(
                    _OutputDesc(
                        task_index=task_index,
                        output_index=i,
                        hf_name=name,
                        shape=local_shape,
                        dtype=dtype,
                        mapping_type=mapping_type,
                        kind="replicated" if expert_replicated else kind,
                        full_send_reason=None,
                        params=params,
                    )
                )
            return tuple(descs)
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
        if is_expert:
            common, reason = _expert_common_params(mapping, task, geometry, global_param)
            if common is None:
                return static_outputs(
                    task=task,
                    mapping=mapping,
                    task_index=task_index,
                    reason=reason or FullSendReason.EP_ORDER_UNKNOWN,
                    geometry=geometry,
                    local_shape=local_shape,
                    dtype=dtype,
                    mapping_type=mapping_type,
                )
            gate_shape = (local_shape[0] // 2, *local_shape[1:])
            descs = []
            output_index = 0
            for part in ("gate", "up"):
                for i in range(common["ep_size"]):
                    global_id = common["local_expert_id"] + common["local_experts"] * i
                    name = _replace_expert_id(str(hf_param[part]), global_id)
                    if name is None:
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
                    params = dict(common)
                    params.update(
                        {
                            "gate_shape": gate_shape,
                            "up_shape": gate_shape,
                            "tp_rank": 0,
                            "tp_size": 1,
                            "is_expert": True,
                            "part": part,
                            "owner_ep_rank": i,
                            "global_expert_id": global_id,
                        }
                    )
                    descs.append(
                        _OutputDesc(
                            task_index=task_index,
                            output_index=output_index,
                            hf_name=name,
                            shape=gate_shape,
                            dtype=dtype,
                            mapping_type=mapping_type,
                            kind="gated_mlp",
                            full_send_reason=None,
                            params=params,
                        )
                    )
                    output_index += 1
            return tuple(descs)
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
        if params.get("is_expert"):
            if (
                coords.ep_size != int(params["ep_size"])
                or coords.ep_rank != int(params["owner_ep_rank"])
            ):
                return ()
            return sharded_regions(rank, 0, desc.shape, 0, 0, 1)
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
        if params.get("is_expert"):
            if (
                coords.ep_size != int(params["ep_size"])
                or coords.ep_rank != int(params["owner_ep_rank"])
            ):
                return ()
            return sharded_regions(
                rank,
                0,
                desc.shape,
                int(params["shard_dim"]),
                int(params["tp_rank"]),
                int(params["tp_size"]),
            )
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
    if kind == "gdn_linear_separate":
        qkv, z, b, a = gdn_linear_separate_regions(
            rank=rank,
            local_bit_offset=0,
            key_head_dim=int(params["key_head_dim"]),
            value_head_dim=int(params["value_head_dim"]),
            num_key_heads=int(params["num_key_heads"]),
            num_value_heads=int(params["num_value_heads"]),
            hidden_size=int(params["hidden_size"]),
            tp_rank=int(params["tp_rank"]),
            tp_size=int(params["tp_size"]),
        )
        return (qkv, z, b, a)[desc.output_index]
    if kind == "gdn_linear":
        qkvz, ba = gdn_linear_regions(
            rank=rank,
            local_bit_offset=0,
            key_head_dim=int(params["key_head_dim"]),
            value_head_dim=int(params["value_head_dim"]),
            num_key_heads=int(params["num_key_heads"]),
            num_value_heads=int(params["num_value_heads"]),
            hidden_size=int(params["hidden_size"]),
            tp_rank=int(params["tp_rank"]),
            tp_size=int(params["tp_size"]),
        )
        return (qkvz, ba)[desc.output_index]
    if kind == "gdn_conv1d":
        return gdn_conv1d_regions(
            rank=rank,
            local_bit_offset=0,
            key_head_dim=int(params["key_head_dim"]),
            value_head_dim=int(params["value_head_dim"]),
            num_key_heads=int(params["num_key_heads"]),
            num_value_heads=int(params["num_value_heads"]),
            tail_shape=params["tail"],
            tp_rank=int(params["tp_rank"]),
            tp_size=int(params["tp_size"]),
        )
    if kind == "gated_mlp":
        if params.get("is_expert"):
            if (
                coords.ep_size != int(params["ep_size"])
                or coords.ep_rank != int(params["owner_ep_rank"])
            ):
                return ()
            gate_regions, up_regions = gated_mlp_regions(
                rank=rank,
                local_bit_offset=0,
                gate_shape=params["gate_shape"],
                up_shape=params["up_shape"],
                tp_rank=0,
                tp_size=1,
            )
            return gate_regions if params["part"] == "gate" else up_regions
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


def preflight_static_task_reasons(
    tasks: Sequence[Any],
    bindings_by_task: Mapping[int, LocalBitBinding],
    *,
    buffer_param_ids: Sequence[int] = (),
    geometry: Optional[ModelGeometry] = None,
    checkpoint_header: Any = None,
    rank: Optional[int] = None,
    log: Optional[logging.Logger] = None,
) -> dict[int, tuple[FullSendReason, str]]:
    """Startup preflight: module-structure buffers (``expert_bias``) are static FULL.

    Only buffers are classified per rank here (their module structure is
    identical on all ranks).  A task missing an optimizer binding on some rank
    is legitimate under DP>1 and is not marked here; no-binding-on-all-ranks is
    handled globally and consistently by the combine demote step.
    """
    log = log or logger
    buffer_ids = {int(value) for value in buffer_param_ids}
    reasons: dict[int, tuple[FullSendReason, str]] = {}
    reason_counts: dict[str, int] = {}
    output_count = 0
    total_bytes = 0
    for task_index, task in enumerate(tasks):
        param = _attr(task, "param_weight", None)
        if param is None or task_index in bindings_by_task:
            continue
        # Only module-structure-identical buffers are marked here.  A missing
        # optimizer binding can be legitimate on some DP ranks (small params
        # live on one DP shard); no-binding-on-any-rank is handled globally by
        # the combine zero-region degrade.
        if id(param) not in buffer_ids:
            continue
        reason = FullSendReason.PERSISTENT_BUFFER
        detail = "buffer"
        reasons[task_index] = (reason, detail)
        global_name = str(
            _first_not_none(
                _attr(task, "global_param_name", None),
                _attr(task, "param_name", None),
                _attr(_attr(task, "mapping", None), "megatron_param", ""),
            )
        )
        descs = []
        if geometry is not None:
            try:
                descs = list(
                    describe_task_outputs(
                        task, geometry, task_index, checkpoint_header=checkpoint_header
                    )
                )
            except (ContributionError, MappingShapeUnavailable, CheckpointHeaderError):
                descs = []
        names: list[str] = []
        if descs:
            for desc in descs:
                names.append(desc.hf_name)
                output_count += 1
                elem = torch.empty((), dtype=desc.dtype).element_size()
                total_bytes += math.prod(desc.shape) * elem
                reason_counts[reason.name] = reason_counts.get(reason.name, 0) + 1
        else:
            hf_param = _attr(_attr(task, "mapping", None), "hf_param", None)
            name = str(hf_param) if hf_param is not None else global_name
            names.append(name)
            output_count += 1
            total_bytes += int(param.numel()) * int(param.element_size())
            reason_counts[reason.name] = reason_counts.get(reason.name, 0) + 1
        for name in names:
            log.info(
                "[delta preflight] static FULL hf_name=%s task=%d reason=%s "
                "detail=%s global_param=%s is_buffer=%s rank=%s",
                name,
                task_index,
                reason.name,
                detail,
                global_name,
                True,
                rank,
            )
    log.info(
        "[delta preflight] summary rank=%s static_full_tasks=%d "
        "static_full_outputs=%d static_full_bytes=%d reasons=%s",
        rank,
        len(reasons),
        output_count,
        total_bytes,
        reason_counts,
    )
    return reasons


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
    static_task_reasons: Optional[Mapping[int, tuple[FullSendReason, str]]] = None,
) -> tuple[TaskOutputContribution, ...]:
    """Build one rank's contribution entries for every final HF output.

    Every rank passes the same task list, so the output order and metadata are
    identical across ranks; only ``regions`` (from this rank's bindings)
    differ.  Grouped-expert tasks sharing an HF output collapse into one entry
    emitted at the last contributing task position, matching Bridge's grouped
    export.
    """
    excluded = set(static_excluded)
    task_reasons = static_task_reasons or {}
    grouped: dict[tuple[str, str], list[_OutputDesc]] = {}
    ungrouped: dict[tuple[int, int], _OutputDesc] = {}
    no_output_names: set[str] = set()
    for task_index, task in enumerate(tasks):
        mapping = _attr(task, "mapping", None)
        if mapping is not None and _mapping_kind(mapping, task) == "no_output":
            hf_param = _attr(mapping, "hf_param", None)
            if isinstance(hf_param, Mapping):
                no_output_names.update(str(value) for value in hf_param.values())
            elif hf_param is not None:
                no_output_names.add(str(hf_param))
        descs = describe_task_outputs(
            task, geometry, task_index, checkpoint_header=checkpoint_header
        )
        checked = []
        for desc in descs:
            if desc.full_send_reason is None and desc.params.get("is_expert"):
                desc_ep = int(desc.params.get("ep_size", coords.ep_size))
                desc_etp = int(desc.params.get("etp_size", coords.etp_size))
                if desc_ep != coords.ep_size or desc_etp != coords.etp_size:
                    logger.warning(
                        "[delta table] static FULL hf_name=%s task=%d "
                        "reason=%s detail=EP/ETP coords mismatch "
                        "(mapping ep=%d etp=%d, coords ep=%d etp=%d)",
                        desc.hf_name,
                        task_index,
                        FullSendReason.EP_ORDER_UNKNOWN.name,
                        desc_ep,
                        desc_etp,
                        coords.ep_size,
                        coords.etp_size,
                    )
                    desc = replace(
                        desc,
                        full_send_reason=FullSendReason.EP_ORDER_UNKNOWN,
                        params={},
                    )
            checked.append(desc)
        descs = tuple(checked)
        reason_entry = task_reasons.get(task_index)
        if reason_entry is not None:
            reason, detail = reason_entry
            forced = []
            for desc in descs:
                if desc.full_send_reason is None:
                    desc = replace(desc, full_send_reason=reason, params={})
                forced.append(desc)
            descs = tuple(forced)
        for desc in descs:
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
    # A mapping that emits no output (e.g. _HCAlphaSecondaryMapping) shares its
    # hf_param with a primary composite output.  If that primary output is ever
    # countable/delta-capable while the no-output sibling exists, demote it to
    # static FULL so the shared HF tensor cannot be sent as delta without the
    # sibling's data.
    if no_output_names:
        guarded = []
        for entry in entries:
            if entry.hf_name in no_output_names and entry.full_send_reason is None:
                logger.warning(
                    "[delta table] static FULL hf_name=%s reason=%s "
                    "detail=no_output task shares hf_param",
                    entry.hf_name,
                    FullSendReason.UNSUPPORTED_MAPPING.name,
                )
                entry = replace(
                    entry,
                    full_send_reason=FullSendReason.UNSUPPORTED_MAPPING,
                    regions=(),
                )
            guarded.append(entry)
        entries = guarded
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
    # Any countable output with no regions on any rank cannot be a delta;
    # degrade it globally via the builder method and log each tensor.
    demoted = builder.demote_uncovered_to_full(
        FullSendReason.TRACKER_UNAVAILABLE
    )
    for hf_name in demoted:
        logger.warning(
            "[delta table] static FULL hf_name=%s reason=%s detail=%s",
            hf_name,
            FullSendReason.TRACKER_UNAVAILABLE.name,
            "zero regions across all ranks (no binding or EP owner mismatch)",
        )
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
    static_task_reasons: Optional[Mapping[int, tuple[FullSendReason, str]]] = None,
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
        static_task_reasons=static_task_reasons,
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
    static_task_reasons: Optional[Mapping[int, tuple[FullSendReason, str]]] = None,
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
            static_task_reasons=static_task_reasons,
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


