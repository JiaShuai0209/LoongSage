"""Verbatim reference copies from pinned Megatron-Bridge.

Source: NVIDIA-NeMo/Megatron-Bridge commit 17530a274,
``src/megatron/bridge/models/conversion/param_mapping.py``.
Functions below (merge_qkv_weights, split_qkv_weights, merge_qkv_biases,
split_qkv_biases) are copied verbatim; gated_mlp_export_shards and
ep_global_expert_names copy the corresponding bodies from GatedMLPMapping
(megatron_to_hf) and gather_from_ep_ranks.
"""

from __future__ import annotations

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


def gated_mlp_export_shards(gathered_shards: List[torch.Tensor]):
    """Copied from GatedMLPMapping.megatron_to_hf (tp_size > 1 branch)."""
    gate_parts = []
    up_parts = []
    for shard in gathered_shards:
        gate_shard, up_shard = torch.chunk(shard, 2, dim=0)
        gate_parts.append(gate_shard)
        up_parts.append(up_shard)
    gate = torch.cat(gate_parts, dim=0)
    up = torch.cat(up_parts, dim=0)
    return gate, up


def ep_global_expert_names(
    num_experts: int, ep_size: int, local_expert_number: int, hf_param_name: str
) -> List[str]:
    """Copied naming logic from MegatronParamMapping.gather_from_ep_ranks."""
    num_experts_per_rank = num_experts // ep_size
    local_expert_number = int(local_expert_number) % num_experts_per_rank
    import re

    return [
        re.sub(
            r"experts\.(\d+)",
            f"experts.{int(local_expert_number) + num_experts_per_rank * i}",
            str(hf_param_name),
        )
        for i in range(ep_size)
    ]



def gated_mlp_import_shards(gate: torch.Tensor, up: torch.Tensor, tp_size: int):
    """Copied from GatedMLPMapping.hf_to_megatron shard layout (TP split)."""
    gate_splits = torch.chunk(gate, tp_size, dim=0)
    up_splits = torch.chunk(up, tp_size, dim=0)
    return [torch.cat([gate_splits[i], up_splits[i]], dim=0) for i in range(tp_size)]
