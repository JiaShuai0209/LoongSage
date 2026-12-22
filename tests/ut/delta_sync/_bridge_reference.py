"""Verbatim reference copies from pinned Megatron-Bridge.

Source: NVIDIA-NeMo/Megatron-Bridge commit 17530a274,
``src/megatron/bridge/models/conversion/param_mapping.py``.
Original-code vs wrapper map:
- merge_qkv_biases, split_qkv_biases, merge_qkv_weights, merge_qkvg_weights,
  split_qkv_weights: ORIGINAL function definitions copied verbatim.
- GatedMLPMappingReference.hf_to_megatron / .megatron_to_hf: ORIGINAL method
  bodies copied verbatim from GatedMLPMapping; the class's other methods and
  the module-level helpers below them are WRAPPER stand-ins for Bridge
  infrastructure (broadcast/dequant/TP-gather/scatter/module lookup).
- GatherFromEpRanksReference.gathered_expert_param_names: ORIGINAL code block
  copied verbatim from MegatronParamMapping.gather_from_ep_ranks;
  extract_expert_number_from_param and the class __init__ are WRAPPERs.
- gated_mlp_export_shards / gated_mlp_import_shards: WRAPPER helpers that
  invoke the reference methods above.
"""


from __future__ import annotations

import re

from typing import Dict, List, Optional, Tuple

import torch

def merge_qkv_biases(config: TransformerConfig, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Merge separate Q, K, V bias vectors into Megatron's interleaved QKV format.

    Args:
        config (TransformerConfig): Transformer configuration.
        q (torch.Tensor): Query projection biases [hidden_size].
        k (torch.Tensor): Key projection biases [kv_hidden_size].
        v (torch.Tensor): Value projection biases [kv_hidden_size].

    Returns:
        torch.Tensor: Interleaved QKV biases in Megatron format as 1D tensor.
    """
    head_num = config.num_attention_heads
    num_query_groups = config.num_query_groups
    heads_per_group = head_num // num_query_groups
    head_size = config.kv_channels or (config.hidden_size // head_num)

    # Reshape biases to expose head dimension
    if getattr(config, "attention_output_gate", False):
        q, z = torch.chunk(q.view(head_num, head_size * 2), 2, dim=-1)
    else:
        q = q.view(head_num, head_size)
    k = k.view(num_query_groups, head_size)
    v = v.view(num_query_groups, head_size)

    # Interleave in Megatron pattern: [q1...qn, k1, v1, q1...qn, k2, v2, ...]
    qkv_biases = []
    for i in range(num_query_groups):
        qkv_biases.append(q[i * heads_per_group : (i + 1) * heads_per_group, :])
        if getattr(config, "attention_output_gate", False):
            qkv_biases.append(z[i * heads_per_group : (i + 1) * heads_per_group, :])
        qkv_biases.append(k[i : i + 1, :])
        qkv_biases.append(v[i : i + 1, :])

    # Concatenate and flatten back to 1D
    qkv = torch.cat(qkv_biases)
    return qkv.flatten()


def split_qkv_biases(config: TransformerConfig, qkv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split Megatron's interleaved QKV bias into separate Q, K, V biases.

    Args:
        config (TransformerConfig): Transformer configuration.
        qkv (torch.Tensor): Interleaved QKV biases in Megatron format (1D
            tensor).

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Tuple of (Q, K, V) bias vectors.
    """
    head_num = config.num_attention_heads
    num_query_groups = config.num_query_groups
    heads_per_group = head_num // num_query_groups
    head_size = config.kv_channels or (config.hidden_size // head_num)
    if getattr(config, "attention_output_gate", False):
        qkv_total_dim = 2 * head_num + 2 * num_query_groups
        total_heads_per_group = 2 * heads_per_group + 2
    else:
        qkv_total_dim = head_num + 2 * num_query_groups
        total_heads_per_group = heads_per_group + 2

    # Reshape to expose interleaved structure
    qkv = qkv.reshape(qkv_total_dim, head_size)

    # Extract Q, K, V from interleaved pattern
    q_slice = torch.cat(
        [
            torch.arange(total_heads_per_group * i, total_heads_per_group * i + heads_per_group, device=qkv.device)
            for i in range(num_query_groups)
        ]
    )
    k_slice = torch.arange(total_heads_per_group - 2, qkv_total_dim, total_heads_per_group, device=qkv.device)
    v_slice = torch.arange(total_heads_per_group - 1, qkv_total_dim, total_heads_per_group, device=qkv.device)

    if getattr(config, "attention_output_gate", False):
        z_slice = torch.cat(
            [
                torch.arange(
                    total_heads_per_group * i + heads_per_group,
                    total_heads_per_group * i + heads_per_group * 2,
                    device=qkv.device,
                )
                for i in range(num_query_groups)
            ]
        )
        # In HF implementation, matrix Q and Z are mixed, so we need to concatenate them.
        q = torch.cat([qkv[q_slice], qkv[z_slice]], dim=1).flatten()
    else:
        q = qkv[q_slice].flatten()
    k = qkv[k_slice].flatten()
    v = qkv[v_slice].flatten()

    return q, k, v


def merge_qkv_weights(provider: TransformerConfig, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Merge separate Q, K, V weight matrices into Megatron's interleaved QKV format.

    Args:
        provider (TransformerConfig): Model configuration provider.
        q (torch.Tensor): Query projection weights [hidden_size, hidden_size] or
            bias [hidden_size].
        k (torch.Tensor): Key projection weights [kv_hidden_size, hidden_size]
            or bias [kv_hidden_size].
        v (torch.Tensor): Value projection weights [kv_hidden_size,
            hidden_size] or bias [kv_hidden_size].

    Returns:
        torch.Tensor: Interleaved QKV weights in Megatron format.
    """
    head_num = provider.num_attention_heads
    num_query_groups = provider.num_query_groups
    heads_per_group = head_num // num_query_groups
    head_size = provider.kv_channels or (provider.hidden_size // head_num)
    hidden_size = provider.hidden_size
    is_bias = q.ndim == 1
    q_head_size = head_size * 2 if getattr(provider, "attention_output_gate", False) else head_size

    # Reshape to expose head dimension
    if is_bias:
        q_reshaped = q.view(head_num, q_head_size)
        k_reshaped = k.view(num_query_groups, head_size)
        v_reshaped = v.view(num_query_groups, head_size)
    else:
        q_reshaped = q.view(head_num, q_head_size, hidden_size)
        k_reshaped = k.view(num_query_groups, head_size, hidden_size)
        v_reshaped = v.view(num_query_groups, head_size, hidden_size)
    if getattr(provider, "attention_output_gate", False):
        q_reshaped, z_reshaped = torch.chunk(q_reshaped, 2, dim=1)

    # Interleave in Megatron pattern: [q1...qn, k1, v1, q1...qn, k2, v2, ...]
    qkv_weights = []
    for i in range(num_query_groups):
        q_group = q_reshaped[i * heads_per_group : (i + 1) * heads_per_group]
        k_group = k_reshaped[i : i + 1]
        v_group = v_reshaped[i : i + 1]
        if getattr(provider, "attention_output_gate", False):
            z_group = z_reshaped[i * heads_per_group : (i + 1) * heads_per_group]
            qkv_weights.extend([q_group, z_group, k_group, v_group])
        else:
            qkv_weights.extend([q_group, k_group, v_group])

    qkv = torch.cat(qkv_weights, dim=0)

    assert q.numel() + k.numel() + v.numel() == qkv.numel(), (
        f"QKV weights are not correctly merged, {q.shape=}, {k.shape=}, {v.shape=}, {qkv.shape=}"
    )

    # Final reshape
    if is_bias:
        return qkv.reshape(-1)
    else:
        return qkv.reshape([-1, hidden_size])


def merge_qkvg_weights(
    provider: TransformerConfig,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
) -> torch.Tensor:
    """Merge Q, K, V, and per-head scalar gate into Megatron's fused linear_qkv format.

    Layout is selected by ``provider.attention_output_gate``:

    * ``False``: standard GQA-interleaved QKV block followed by ``num_heads``
      scalar gate rows.
    * ``True``: Megatron-Core gated-attention layout ``[Q, gate, K, V]`` per
      query group. The HF scalar gate row for each head is expanded across the
      head dimension so MCore can apply it elementwise after attention.

    Args:
        provider: Model configuration provider.
        q/k/v: Same as :func:`merge_qkv_weights`.
        g: Per-head gate projection weights ``[num_heads, hidden_size]`` (bias
            shape ``[num_heads]``).
    """
    if getattr(provider, "attention_output_gate", False):
        head_num = provider.num_attention_heads
        num_query_groups = provider.num_query_groups
        heads_per_group = head_num // num_query_groups
        head_size = provider.kv_channels or (provider.hidden_size // head_num)
        hidden_size = provider.hidden_size

        if g.ndim != q.ndim:
            raise ValueError(f"QKV/gate tensor rank mismatch: q.ndim={q.ndim}, g.ndim={g.ndim}")
        if g.shape[0] != head_num:
            raise ValueError(f"Expected scalar gate rows for {head_num} heads, got shape={tuple(g.shape)}")

        q_reshaped = q.view(head_num, head_size, hidden_size)
        k_reshaped = k.view(num_query_groups, head_size, hidden_size)
        v_reshaped = v.view(num_query_groups, head_size, hidden_size)
        g_reshaped = g.view(head_num, 1, hidden_size).expand(-1, head_size, -1)

        qkvg_weights = []
        for i in range(num_query_groups):
            q_group = q_reshaped[i * heads_per_group : (i + 1) * heads_per_group]
            g_group = g_reshaped[i * heads_per_group : (i + 1) * heads_per_group]
            k_group = k_reshaped[i : i + 1]
            v_group = v_reshaped[i : i + 1]
            qkvg_weights.extend([q_group, g_group, k_group, v_group])
        return torch.cat(qkvg_weights, dim=0).reshape(-1, hidden_size)

    qkv = merge_qkv_weights(provider, q, k, v)
    if g.ndim != qkv.ndim:
        raise ValueError(f"QKV/gate tensor rank mismatch: qkv.ndim={qkv.ndim}, g.ndim={g.ndim}")
    return torch.cat([qkv, g], dim=0)


def split_qkv_weights(
    provider: TransformerConfig,
    qkv: torch.Tensor,
    feature_dim: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split Megatron's interleaved QKV tensor into separate Q, K, V matrices.

    Args:
        provider (TransformerConfig): Model configuration provider.
        qkv (torch.Tensor): Interleaved QKV weights in Megatron format.
        feature_dim: Trailing tensor dimension used for reshape/split.
            Defaults to ``provider.hidden_size`` for base weights, but LoRA
            paths can pass the adapter rank explicitly.

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Tuple of (Q, K, V)
            weight matrices.
    """
    head_num = provider.num_attention_heads
    num_query_groups = provider.num_query_groups
    heads_per_group = head_num // num_query_groups
    head_size = provider.kv_channels or (provider.hidden_size // head_num)
    if getattr(provider, "attention_output_gate", False):
        qkv_total_dim = 2 * head_num + 2 * num_query_groups
        total_heads_per_group = 2 * heads_per_group + 2
    else:
        qkv_total_dim = head_num + 2 * num_query_groups
        total_heads_per_group = heads_per_group + 2
    is_bias = qkv.ndim == 1

    if is_bias:
        hidden_size = 1
        qkv_reshaped = qkv.view(qkv_total_dim, head_size)
    elif feature_dim is not None:
        # Explicit feature_dim (e.g. LoRA rank).
        hidden_size = feature_dim
        qkv_reshaped = qkv.view(qkv_total_dim, head_size, hidden_size)
    else:
        hidden_size = provider.hidden_size
        qkv_reshaped = qkv.view(qkv_total_dim, head_size, hidden_size)

    # Extract Q, K, V from interleaved pattern
    q_slice = torch.cat(
        [
            torch.arange(total_heads_per_group * i, total_heads_per_group * i + heads_per_group, device=qkv.device)
            for i in range(num_query_groups)
        ]
    )
    k_slice = torch.arange(total_heads_per_group - 2, qkv_total_dim, total_heads_per_group, device=qkv.device)
    v_slice = torch.arange(total_heads_per_group - 1, qkv_total_dim, total_heads_per_group, device=qkv.device)

    if getattr(provider, "attention_output_gate", False):
        z_slice = torch.cat(
            [
                torch.arange(
                    total_heads_per_group * i + heads_per_group,
                    total_heads_per_group * i + heads_per_group * 2,
                    device=qkv.device,
                )
                for i in range(num_query_groups)
            ]
        )
        # In HF implementation, matrix Q and Z are mixed, so we need to concatenate them.
        q = torch.cat([qkv_reshaped[q_slice], qkv_reshaped[z_slice]], dim=1)
    else:
        q = qkv_reshaped[q_slice]
    k = qkv_reshaped[k_slice]
    v = qkv_reshaped[v_slice]

    assert q.numel() + k.numel() + v.numel() == qkv.numel(), (
        f"QKV weights are not correctly merged, {q.shape=}, {k.shape=}, {v.shape=}, {qkv.shape=}"
    )

    if is_bias:
        q = q.reshape(-1)
        k = k.reshape(-1)
        v = v.reshape(-1)
    else:
        q = q.reshape(-1, hidden_size)
        k = k.reshape(-1, hidden_size)
        v = v.reshape(-1, hidden_size)

    return q, k, v


# ---------------------------------------------------------------------------
# WRAPPER stand-ins and VERBATIM original methods for GatedMLPMapping
# ---------------------------------------------------------------------------


class _DTensor:
    """WRAPPER stand-in type for megatron DTensor (never instantiated here)."""


class _ParamInfo:
    """WRAPPER carrying the shape/dtype/device attributes Bridge reads."""

    def __init__(self, shape, dtype, device):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device


def _module_uses_fsdp(megatron_module) -> bool:
    """WRAPPER for pinned Bridge helper; tests exercise the non-FSDP branch."""
    del megatron_module
    return False


def get_module_and_param_from_name(megatron_module, normalized_param):
    """WRAPPER for Bridge module/parameter lookup; returns ParamInfo dummy."""
    del normalized_param
    return None, megatron_module


def _get_mapping_shape(target_param):
    """WRAPPER for Bridge helper reading the target parameter shape."""
    return target_param.shape


class GatedMLPMappingReference:
    """Minimal stand-in carrying the ORIGINAL GatedMLPMapping methods.

    ORIGINAL (verbatim): ``hf_to_megatron`` and ``megatron_to_hf`` method
    bodies copied from Megatron-Bridge ``param_mapping.py`` (commit 17530a274).
    WRAPPER: ``__init__`` and the stand-in methods named in the comments below.
    """

    def __init__(
        self,
        tp_size: int = 1,
        tp_rank: int = 0,
        megatron_param: str = "mlp.weight",
        hf_param: Optional[Dict[str, str]] = None,
        tp_shards: Optional[List[torch.Tensor]] = None,
    ):
        # WRAPPER state normally provided by MegatronParamMapping.__init__.
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.megatron_param = megatron_param
        self.hf_param = hf_param or {"gate": "mlp.gate", "up": "mlp.up"}
        self.is_expert = False
        self._tp_shards = tp_shards

    # WRAPPER stand-ins for parent-class infrastructure used by the methods.
    def _normalize_expert_param_name(self, name):
        return name

    def broadcast_from_pp_rank(self, megatron_weights, cache_key=None):
        del cache_key
        return megatron_weights

    def maybe_dequantize(self, megatron_weights):
        return megatron_weights

    def gather_from_tp_ranks(self, megatron_weights):
        del megatron_weights
        return self._tp_shards

    def gather_from_ep_ranks(self, megatron_weights, megatron_module, hf_param_name):
        raise NotImplementedError("tests use non-expert GatedMLP reference")

    def scatter_to_tp_ranks(self, splits, output_shape, dtype, device):
        del output_shape, dtype, device
        return splits

    def hf_to_megatron(
        self,
        hf_weights: Dict[str, torch.Tensor],
        megatron_module: nn.Module,
    ) -> torch.Tensor:
        """Split gate and up separately, then concatenate corresponding shards."""
        # >>> BEGIN ORIGINAL (verbatim GatedMLPMapping.hf_to_megatron) >>>
        # For single TP, just concatenate and return
        if self.tp_size == 1:
            return torch.cat([hf_weights["gate"], hf_weights["up"]], dim=0)

        # Get target parameter info from megatron module
        # Some parameters are named with global expert number, e.g. experts.weight15,
        # normalize it to experts.weight0, note we are only use the shape, dtype, device info,
        # not the actual value, so it is safe to do this.
        normalized_param = self._normalize_expert_param_name(self.megatron_param)
        _, target_param = get_module_and_param_from_name(megatron_module, normalized_param)

        # On rank 0, split gate and up separately, then concatenate corresponding pieces
        if self.tp_rank == 0:
            gate = hf_weights["gate"]
            up = hf_weights["up"]

            # Verify shapes match
            assert gate.shape == up.shape, "Gate and up weights must have the same shape"

            # Check divisibility for TP splitting
            gate_output_size = gate.shape[0]
            if gate_output_size % self.tp_size != 0:
                raise ValueError(
                    f"Cannot evenly split gate dimension 0 size {gate_output_size} across {self.tp_size} TP ranks"
                )

            # Split gate and up separately along output dimension (dim 0)
            # This works for both bias (1D) and weight (2D) tensors
            gate_splits = torch.chunk(gate, self.tp_size, dim=0)
            up_splits = torch.chunk(up, self.tp_size, dim=0)

            # Concatenate corresponding pieces: [gate_shard_i; up_shard_i] for each rank i
            splits = [torch.cat([gate_splits[i], up_splits[i]], dim=0) for i in range(self.tp_size)]
        else:
            splits = None

        if isinstance(target_param, DTensor):
            output_shape = target_param.orig_param.shape
        else:
            output_shape = _get_mapping_shape(target_param)
        # Scatter the concatenated shards to each rank
        return self.scatter_to_tp_ranks(
            splits,
            output_shape,
            target_param.dtype,
            target_param.device,
        )
        # <<< END ORIGINAL <<<

    def megatron_to_hf(
        self,
        megatron_weights: Optional[torch.Tensor],
        megatron_module: Optional[nn.Module],
    ) -> Dict[str, torch.Tensor]:
        """Gather concatenated shards and split into gate and up."""
        # >>> BEGIN ORIGINAL (verbatim GatedMLPMapping.megatron_to_hf) >>>
        # Handle cross-PP broadcast first
        megatron_weights = self.broadcast_from_pp_rank(megatron_weights, cache_key=str(self.hf_param))

        if megatron_weights is None:
            return {}

        # Dequantize if needed
        megatron_weights = self.maybe_dequantize(megatron_weights)

        # Handle TP gathering
        if self.tp_size == 1:
            # No TP, just split the concatenated tensor
            fused_mlp = megatron_weights
            gate, up = torch.chunk(fused_mlp, 2, dim=0)

        else:
            if _module_uses_fsdp(megatron_module):
                gathered_shards = torch.chunk(megatron_weights, self.tp_size, dim=0)
            else:
                # Gather shards from all TP ranks
                gathered_shards = self.gather_from_tp_ranks(megatron_weights)

            # Split each shard back into gate and up parts
            gate_parts = []
            up_parts = []
            for shard in gathered_shards:
                # Each shard is [gate_shard; up_shard] concatenated along dim 0
                # This works for both bias (1D) and weight (2D) tensors
                gate_shard, up_shard = torch.chunk(shard, 2, dim=0)
                gate_parts.append(gate_shard)
                up_parts.append(up_shard)

            # Concatenate all gate parts and all up parts separately
            gate = torch.cat(gate_parts, dim=0)
            up = torch.cat(up_parts, dim=0)

        if self.is_expert:
            gathered_gate_weights_dict = self.gather_from_ep_ranks(gate, megatron_module, self.hf_param["gate"])
            gathered_up_weights_dict = self.gather_from_ep_ranks(up, megatron_module, self.hf_param["up"])
            return {**gathered_gate_weights_dict, **gathered_up_weights_dict}

        return {self.hf_param["gate"]: gate, self.hf_param["up"]: up}
        # <<< END ORIGINAL <<<


# WRAPPER: module-level names referenced verbatim by the methods above.
DTensor = _DTensor
nn = torch.nn


def gated_mlp_export_shards(gathered_shards: List[torch.Tensor]):
    """WRAPPER calling GatedMLPMappingReference.megatron_to_hf (ORIGINAL body)."""
    if len(gathered_shards) == 1:
        ref = GatedMLPMappingReference(tp_size=1, tp_rank=0)
        result = ref.megatron_to_hf(gathered_shards[0], None)
    else:
        ref = GatedMLPMappingReference(
            tp_size=len(gathered_shards),
            tp_rank=0,
            tp_shards=list(gathered_shards),
        )
        result = ref.megatron_to_hf(gathered_shards[0], None)
    return result[ref.hf_param["gate"]], result[ref.hf_param["up"]]


def gated_mlp_import_shards(gate: torch.Tensor, up: torch.Tensor, tp_size: int):
    """WRAPPER calling GatedMLPMappingReference.hf_to_megatron (ORIGINAL body)."""
    ref = GatedMLPMappingReference(tp_size=tp_size, tp_rank=0)
    if tp_size == 1:
        return [ref.hf_to_megatron({"gate": gate, "up": up}, None)]
    info = _ParamInfo(
        shape=(gate.shape[0] * 2, *gate.shape[1:]),
        dtype=gate.dtype,
        device=gate.device,
    )
    return ref.hf_to_megatron({"gate": gate, "up": up}, info)


# ---------------------------------------------------------------------------
# WRAPPER stand-ins and VERBATIM original block for gather_from_ep_ranks
# ---------------------------------------------------------------------------


def extract_expert_number_from_param(param_name) -> int:
    """WRAPPER for megatron.bridge.utils.common_utils helper (regex parse)."""
    match = re.search(r"experts\.(\d+)", str(param_name))
    if match is None:
        raise ValueError(f"no expert index in parameter name {param_name!r}")
    return int(match.group(1))


class GatherFromEpRanksReference:
    """Reference carrying the ORIGINAL expert-name block from Bridge.

    ORIGINAL (verbatim): body of ``gathered_expert_param_names`` from
    ``MegatronParamMapping.gather_from_ep_ranks`` (commit 17530a274).
    WRAPPER: ``__init__`` supplies the local expert-rank state that Bridge
    reads from config/broadcast, and ``extract_expert_number_from_param`` is a
    stand-in for the imported utility.
    """

    def __init__(self, megatron_param: str, ep_size: int, num_experts_per_rank: int):
        self.megatron_param = megatron_param
        self.ep_size = ep_size
        self.num_experts_per_rank = num_experts_per_rank

    def gathered_expert_param_names(self, hf_param_name):
        num_experts_per_rank = self.num_experts_per_rank  # WRAPPER config binding
        # >>> BEGIN ORIGINAL (verbatim from gather_from_ep_ranks) >>>
        global_expert_number = extract_expert_number_from_param(self.megatron_param)
        local_expert_number = global_expert_number % num_experts_per_rank

        # Compute global expert numbers for all EP ranks
        # use regex to replace the local expert number with the global expert number
        gathered_expert_param_names = [
            re.sub(
                r"experts\.(\d+)", f"experts.{int(local_expert_number) + num_experts_per_rank * i}", str(hf_param_name)
            )
            for i in range(self.ep_size)
        ]
        assert str(hf_param_name) in gathered_expert_param_names, (
            f"hf_param_name {hf_param_name} not in gathered_expert_param_names {gathered_expert_param_names}"
        )
        # <<< END ORIGINAL <<<
        return gathered_expert_param_names


# ---------------------------------------------------------------------------
# GDN mappings (GDNLinearMappingSeparate / GDNLinearMapping / GDNConv1dMapping)
# Source: NVIDIA-NeMo/Megatron-Bridge commit 17530a274,
# ``src/megatron/bridge/models/conversion/param_mapping.py``.
# split_gdn_linear_weights, _split_gdn_grouped_to_separate,
# merge_gdn_linear_weights, _fuse_gdn_separate_to_grouped: ORIGINAL functions
# copied verbatim. gdn_*_export_shards: WRAPPER helpers that mimic the
# TP gather + reshape steps of the mapping classes' ``megatron_to_hf``.
# ---------------------------------------------------------------------------


def merge_gdn_linear_weights(
    provider,
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    tp_size: int = 1,
) -> torch.Tensor:
    assert tp_size >= 1, f"tp_size must be greater than 0, but got {tp_size=}"

    hidden_size = provider.hidden_size
    qk_head_dim = provider.linear_key_head_dim
    v_head_dim = provider.linear_value_head_dim
    num_qk_heads = provider.linear_num_key_heads
    num_v_heads = provider.linear_num_value_heads
    qk_dim = qk_head_dim * num_qk_heads
    v_dim = v_head_dim * num_v_heads

    # Reshape to expose head dimension
    qkvz_reshaped = qkvz.reshape(num_qk_heads, (qk_dim * 2 + v_dim * 2) // num_qk_heads, hidden_size)
    ba_reshaped = ba.reshape(num_qk_heads, 2 * num_v_heads // num_qk_heads, hidden_size)
    q, k, v, z = torch.split(
        qkvz_reshaped,
        [
            qk_head_dim,
            qk_head_dim,
            num_v_heads // num_qk_heads * v_head_dim,
            num_v_heads // num_qk_heads * v_head_dim,
        ],
        dim=1,
    )
    b, a = torch.split(
        ba_reshaped,
        [
            num_v_heads // num_qk_heads,
            num_v_heads // num_qk_heads,
        ],
        dim=1,
    )

    q, k, v, z, b, a = [weight.reshape(tp_size, -1, hidden_size) for weight in [q, k, v, z, b, a]]
    in_proj = torch.cat([q, k, v, z, b, a], dim=1)
    in_proj = in_proj.reshape(-1, hidden_size)

    assert in_proj.numel() == qkvz.numel() + ba.numel(), (
        f"QKVZBA weights are not correctly merged, {qkvz.numel()=}, {ba.numel()=}, {in_proj.numel()=}, {tp_size=}"
    )

    return in_proj


def split_gdn_linear_weights(
    provider,
    in_proj: torch.Tensor,
    tp_size: int = 1,
    feature_dim: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert tp_size >= 1, f"tp_size must be greater than 0, but got {tp_size=}"

    feature_dim = provider.hidden_size if feature_dim is None else feature_dim
    qk_head_dim = provider.linear_key_head_dim
    v_head_dim = provider.linear_value_head_dim
    num_qk_heads = provider.linear_num_key_heads
    num_qk_heads_local_tp = provider.linear_num_key_heads // tp_size
    num_v_heads_local_tp = provider.linear_num_value_heads // tp_size
    qk_dim_local_tp = qk_head_dim * num_qk_heads_local_tp
    v_dim_local_tp = v_head_dim * num_v_heads_local_tp

    in_proj = in_proj.reshape(tp_size, -1, feature_dim)
    q, k, v, z, b, a = torch.split(
        in_proj,
        [
            qk_dim_local_tp,
            qk_dim_local_tp,
            v_dim_local_tp,
            v_dim_local_tp,
            num_v_heads_local_tp,
            num_v_heads_local_tp,
        ],
        dim=1,
    )

    q, k, v, z, b, a = [weight.reshape(num_qk_heads, -1, feature_dim) for weight in [q, k, v, z, b, a]]
    qkvz = torch.cat([q, k, v, z], dim=1)
    ba = torch.cat([b, a], dim=1)

    qkvz = qkvz.reshape(-1, feature_dim)
    ba = ba.reshape(-1, feature_dim)

    assert qkvz.numel() + ba.numel() == in_proj.numel(), (
        f"QKVZBA weights are not correctly split, {qkvz.numel()=}, {ba.numel()=}, {in_proj.numel()=}"
    )

    return qkvz, ba


def _split_gdn_grouped_to_separate(
    config,
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    feature_dim: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    feature_dim = config.hidden_size if feature_dim is None else feature_dim
    qk_head_dim = config.linear_key_head_dim
    v_head_dim = config.linear_value_head_dim
    num_qk_heads = config.linear_num_key_heads
    num_v_heads = config.linear_num_value_heads
    v_per_group = num_v_heads // num_qk_heads

    expected_qkvz_dim0 = num_qk_heads * (qk_head_dim * 2 + v_per_group * v_head_dim * 2)
    expected_ba_dim0 = num_qk_heads * v_per_group * 2
    if qkvz.ndim != 2 or qkvz.shape[0] != expected_qkvz_dim0 or qkvz.shape[1] != feature_dim:
        raise ValueError(
            f"qkvz shape mismatch: expected ({expected_qkvz_dim0}, {feature_dim}), got {tuple(qkvz.shape)}"
        )
    if ba.ndim != 2 or ba.shape[0] != expected_ba_dim0 or ba.shape[1] != feature_dim:
        raise ValueError(f"ba shape mismatch: expected ({expected_ba_dim0}, {feature_dim}), got {tuple(ba.shape)}")

    qkvz_g = qkvz.reshape(num_qk_heads, -1, feature_dim)
    q_g, k_g, v_g, z_g = torch.split(
        qkvz_g,
        [qk_head_dim, qk_head_dim, v_per_group * v_head_dim, v_per_group * v_head_dim],
        dim=1,
    )
    q_flat = q_g.reshape(-1, feature_dim)
    k_flat = k_g.reshape(-1, feature_dim)
    v_flat = v_g.reshape(-1, feature_dim)
    z_flat = z_g.reshape(-1, feature_dim)
    qkv = torch.cat([q_flat, k_flat, v_flat], dim=0)

    ba_g = ba.reshape(num_qk_heads, -1, feature_dim)
    b_g, a_g = torch.split(ba_g, [v_per_group, v_per_group], dim=1)
    b_flat = b_g.reshape(-1, feature_dim)
    a_flat = a_g.reshape(-1, feature_dim)

    return qkv, z_flat, b_flat, a_flat


def gdn_linear_separate_export_shards(config, shards):
    """WRAPPER: TP gather (dim 0) + split_gdn_linear_weights + separate split."""
    packed = torch.cat(list(shards), dim=0)
    qkvz, ba = split_gdn_linear_weights(config, packed, tp_size=len(shards))
    return _split_gdn_grouped_to_separate(config, qkvz, ba)


def gdn_linear_export_shards(config, shards):
    """WRAPPER: TP gather (dim 0) + split_gdn_linear_weights (fused qkvz/ba)."""
    packed = torch.cat(list(shards), dim=0)
    return split_gdn_linear_weights(config, packed, tp_size=len(shards))


def gdn_conv1d_export_shards(config, shards):
    """WRAPPER: per-component TP gather then [q; k; v] concatenation."""
    tp_size = len(shards)
    qk_dim = config.linear_key_head_dim * config.linear_num_key_heads
    v_dim = config.linear_value_head_dim * config.linear_num_value_heads
    qk_local = qk_dim // tp_size
    v_local = v_dim // tp_size
    qs, ks, vs = [], [], []
    for shard in shards:
        qs.append(shard[:qk_local])
        ks.append(shard[qk_local : 2 * qk_local])
        vs.append(shard[2 * qk_local : 2 * qk_local + v_local])
    return torch.cat(
        [torch.cat(qs, dim=0), torch.cat(ks, dim=0), torch.cat(vs, dim=0)], dim=0
    )
