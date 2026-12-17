"""Tests for the unique contribution table and mapping geometry.

Reference layouts mirror the pinned Megatron-Bridge mappings:
``megatron.bridge.models.conversion.param_mapping.merge_qkv_weights``,
``split_qkv_weights``, ``GatedMLPMapping.megatron_to_hf``,
``FusedGatedExpertMapping.megatron_to_hf`` and the ED gather order in
``MegatronParamMapping.gather_from_ep_ranks``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

import pytest
import torch

from coda.delta_sync.contribution import (
    BitRegion,
    ContributionError,
    ContributionTable,
    ContributionTableBuilder,
    direct_regions,
    fused_expert_regions,
    fused_gated_expert_regions,
    gated_mlp_regions,
    qkv_hf_shapes,
    qkv_regions,
    replicated_regions,
    restrict_regions_to_local_range,
    sharded_regions,
    shift_local_offsets,
    truncated_vocab_regions,
)
from coda.delta_sync.types import FullSendReason


def _rand_bools(*shape: int, generator: torch.Generator) -> torch.Tensor:
    return torch.randint(0, 2, shape, generator=generator, dtype=torch.uint8).bool()


def _assemble_bools(
    table: ContributionTable,
    tensor_id: int,
    rank_bools: dict[int, torch.Tensor],
) -> torch.Tensor:
    """Simple element loop used as an independent reference consumer."""
    spec = table.tensor(tensor_id)
    out = torch.zeros(spec.numel, dtype=torch.bool)
    touched = torch.zeros(spec.numel, dtype=torch.int16)
    for rank, local_offset, hf_offset, length in table.iter_contiguous_blocks(tensor_id):
        source = rank_bools[rank][local_offset : local_offset + length]
        assert source.numel() == length
        out[hf_offset : hf_offset + length] = source
        touched[hf_offset : hf_offset + length] += 1
    assert (touched <= 1).all()
    return out


def _merge_qkv_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    num_heads: int,
    num_query_groups: int,
    head_size: int,
    hidden_size: int,
    output_gate: bool,
) -> torch.Tensor:
    heads_per_group = num_heads // num_query_groups
    q_head_mult = 2 if output_gate else 1
    q_reshaped = q.reshape(num_heads, q_head_mult, head_size, hidden_size)
    k_reshaped = k.reshape(num_query_groups, 1, head_size, hidden_size)
    v_reshaped = v.reshape(num_query_groups, 1, head_size, hidden_size)
    chunks = []
    for group in range(num_query_groups):
        q_group = q_reshaped[group * heads_per_group : (group + 1) * heads_per_group]
        if output_gate:
            q_part, z_part = torch.chunk(q_group, 2, dim=1)
            chunks.extend([q_part, z_part])
        else:
            chunks.append(q_group)
        chunks.append(k_reshaped[group : group + 1])
        chunks.append(v_reshaped[group : group + 1])
    return torch.cat([torch.cat(chunks, dim=0).reshape(-1, hidden_size)])


def _split_qkv_reference(
    merged: torch.Tensor,
    *,
    num_heads: int,
    num_query_groups: int,
    head_size: int,
    hidden_size: int,
    output_gate: bool,
):
    heads_per_group = num_heads // num_query_groups
    total_per_group = (2 if output_gate else 1) * heads_per_group + 2
    reshaped = merged.reshape(total_per_group * num_query_groups, head_size, hidden_size)
    q_rows, z_rows, k_rows, v_rows = [], [], [], []
    for group in range(num_query_groups):
        base = group * total_per_group
        q_rows.append(reshaped[base : base + heads_per_group])
        if output_gate:
            z_rows.append(reshaped[base + heads_per_group : base + 2 * heads_per_group])
            k_idx = base + 2 * heads_per_group
            v_idx = k_idx + 1
        else:
            k_idx = base + heads_per_group
            v_idx = k_idx + 1
        k_rows.append(reshaped[k_idx : k_idx + 1])
        v_rows.append(reshaped[v_idx : v_idx + 1])
    q = torch.cat(q_rows, dim=0)
    if output_gate:
        z = torch.cat(z_rows, dim=0)
        q = torch.cat([q, z], dim=1)
    k = torch.cat(k_rows, dim=0)
    v = torch.cat(v_rows, dim=0)
    return (
        q.reshape(-1, hidden_size),
        k.reshape(-1, hidden_size),
        v.reshape(-1, hidden_size),
    )


def test_direct_mapping_roundtrips_shape():
    gen = torch.Generator().manual_seed(1)
    shape = (2, 3)
    full = _rand_bools(*shape, generator=gen)
    table_builder = ContributionTableBuilder()
    tid = table_builder.add_tensor("w", shape, torch.bfloat16)
    table_builder.add_regions(tid, direct_regions(0, 0, shape))
    table = table_builder.build()
    assert torch.equal(_assemble_bools(table, tid, {0: full.reshape(-1)}), full.reshape(-1))


@pytest.mark.parametrize("pp", [1, 2])
def test_replicated_mapping_uses_only_owner_stage(pp: int):
    gen = torch.Generator().manual_seed(2 + pp)
    numel = 7
    full = _rand_bools(numel, generator=gen)
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("norm", (numel,), torch.float32)
    ranks = list(range(pp))
    owner = 0
    for rank in ranks:
        builder.add_regions(
            tid, replicated_regions(rank, owner, local_bit_offset=0, numel=numel)
        )
    table = builder.build()
    rank_bools = {rank: full if rank == owner else torch.zeros(numel, dtype=torch.bool) for rank in ranks}
    assert torch.equal(_assemble_bools(table, tid, rank_bools), full)
    non_owner_regions = [
        region
        for rank in ranks
        if rank != owner
        for region in table.regions_for(tid)
        if region.rank == rank
    ]
    assert non_owner_regions == []


@pytest.mark.parametrize("shard_dim", [0, 1])
@pytest.mark.parametrize("tp,dp", [(1, 1), (2, 1), (2, 2), (2, 4)])
def test_column_row_parallel_with_tp_and_dp_split(shard_dim: int, tp: int, dp: int):
    gen = torch.Generator().manual_seed(10 + shard_dim * 100 + tp * 10 + dp)
    shape = (8, 6)
    full = _rand_bools(*shape, generator=gen)
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("w", shape, torch.bfloat16)

    rank_bools: dict[int, torch.Tensor] = {}
    for tp_rank in range(tp):
        full_regions = sharded_regions(0, 0, shape, shard_dim, tp_rank, tp)
        local_shape = list(shape)
        local_shape[shard_dim] //= tp
        local_shape_tuple = tuple(local_shape)
        if shard_dim == 0:
            local_full = full[tp_rank * local_shape_tuple[0] : (tp_rank + 1) * local_shape_tuple[0]]
        else:
            local_full = full[:, tp_rank * local_shape_tuple[1] : (tp_rank + 1) * local_shape_tuple[1]]
        local_flat = local_full.reshape(local_shape_tuple).reshape(-1)
        assert local_flat.numel() % dp == 0
        chunk = local_flat.numel() // dp
        for dp_rank in range(dp):
            rank = tp_rank * dp + dp_rank
            start = dp_rank * chunk
            end = start + chunk
            sliced = restrict_regions_to_local_range(full_regions, start, end)
            # Shift to a non-zero base to exercise local offsets.
            base = 3
            sliced = tuple(replace(region, rank=rank) for region in sliced)
            sliced = shift_local_offsets(sliced, base)
            builder.add_regions(tid, sliced)
            rank_bools[rank] = torch.cat(
                [
                    torch.zeros(base, dtype=torch.bool),
                    local_flat[start:end],
                    torch.ones(2, dtype=torch.bool),
                ]
            )
    table = builder.build()
    assert torch.equal(_assemble_bools(table, tid, rank_bools), full.reshape(-1))


@pytest.mark.parametrize("output_gate", [False, True])
@pytest.mark.parametrize("tp", [1, 2])
def test_qkv_regions_match_bridge_split_merge(output_gate: bool, tp: int):
    gen = torch.Generator().manual_seed(20 + int(output_gate) * 10 + tp)
    num_heads, num_query_groups, head_size, hidden_size = 4, 2, 2, 3
    q_shape, k_shape, v_shape = qkv_hf_shapes(
        num_heads=num_heads,
        num_query_groups=num_query_groups,
        head_size=head_size,
        hidden_size=hidden_size,
        output_gate=output_gate,
    )
    q = _rand_bools(*q_shape, generator=gen)
    k = _rand_bools(*k_shape, generator=gen)
    v = _rand_bools(*v_shape, generator=gen)
    merged = _merge_qkv_reference(
        q,
        k,
        v,
        num_heads=num_heads,
        num_query_groups=num_query_groups,
        head_size=head_size,
        hidden_size=hidden_size,
        output_gate=output_gate,
    )
    ref_q, ref_k, ref_v = _split_qkv_reference(
        merged,
        num_heads=num_heads,
        num_query_groups=num_query_groups,
        head_size=head_size,
        hidden_size=hidden_size,
        output_gate=output_gate,
    )
    assert torch.equal(ref_q.reshape(-1), q.reshape(-1))
    assert torch.equal(ref_k.reshape(-1), k.reshape(-1))
    assert torch.equal(ref_v.reshape(-1), v.reshape(-1))

    builder = ContributionTableBuilder()
    tid_q = builder.add_tensor("q_proj.weight", q_shape, torch.bfloat16)
    tid_k = builder.add_tensor("k_proj.weight", k_shape, torch.bfloat16)
    tid_v = builder.add_tensor("v_proj.weight", v_shape, torch.bfloat16)
    rows_per_rank = merged.shape[0] // tp
    rank_bools: dict[int, torch.Tensor] = {}
    for tp_rank in range(tp):
        local = merged[tp_rank * rows_per_rank : (tp_rank + 1) * rows_per_rank].reshape(-1)
        rank_bools[tp_rank] = local
        q_r, k_r, v_r = qkv_regions(
            rank=tp_rank,
            local_bit_offset=0,
            tp_rank=tp_rank,
            tp_size=tp,
            num_heads=num_heads,
            num_query_groups=num_query_groups,
            head_size=head_size,
            hidden_size=hidden_size,
            output_gate=output_gate,
            is_bias=False,
        )
        builder.add_regions(tid_q, q_r)
        builder.add_regions(tid_k, k_r)
        builder.add_regions(tid_v, v_r)
    table = builder.build()
    assert torch.equal(_assemble_bools(table, tid_q, rank_bools), q.reshape(-1))
    assert torch.equal(_assemble_bools(table, tid_k, rank_bools), k.reshape(-1))
    assert torch.equal(_assemble_bools(table, tid_v, rank_bools), v.reshape(-1))


def test_qkv_bias_shapes_roundtrip():
    gen = torch.Generator().manual_seed(29)
    num_heads, num_query_groups, head_size = 4, 2, 2
    q_shape, k_shape, v_shape = qkv_hf_shapes(
        num_heads=num_heads,
        num_query_groups=num_query_groups,
        head_size=head_size,
        hidden_size=1,
        output_gate=False,
        is_bias=True,
    )
    q = _rand_bools(*q_shape, generator=gen)
    k = _rand_bools(*k_shape, generator=gen)
    v = _rand_bools(*v_shape, generator=gen)
    # Reuse weight merge with hidden_size=1 over 1-D biases by viewing as rows x 1.
    merged = _merge_qkv_reference(
        q.reshape(q_shape[0], 1),
        k.reshape(k_shape[0], 1),
        v.reshape(v_shape[0], 1),
        num_heads=num_heads,
        num_query_groups=num_query_groups,
        head_size=head_size,
        hidden_size=1,
        output_gate=False,
    )
    builder = ContributionTableBuilder()
    tid_q = builder.add_tensor("q_proj.bias", q_shape, torch.bfloat16)
    tid_k = builder.add_tensor("k_proj.bias", k_shape, torch.bfloat16)
    tid_v = builder.add_tensor("v_proj.bias", v_shape, torch.bfloat16)
    rank_bools = {}
    for rank in range(2):
        local = merged[rank * (merged.shape[0] // 2) : (rank + 1) * (merged.shape[0] // 2)].reshape(-1)
        rank_bools[rank] = local
        q_r, k_r, v_r = qkv_regions(
            rank=rank,
            local_bit_offset=0,
            tp_rank=rank,
            tp_size=2,
            num_heads=num_heads,
            num_query_groups=num_query_groups,
            head_size=head_size,
            hidden_size=1,
            output_gate=False,
            is_bias=True,
        )
        builder.add_regions(tid_q, q_r)
        builder.add_regions(tid_k, k_r)
        builder.add_regions(tid_v, v_r)
    table = builder.build()
    assert torch.equal(_assemble_bools(table, tid_q, rank_bools), q)
    assert torch.equal(_assemble_bools(table, tid_k, rank_bools), k)
    assert torch.equal(_assemble_bools(table, tid_v, rank_bools), v)


@pytest.mark.parametrize("tp", [1, 2])
def test_gated_mlp_regions_match_reference(tp: int):
    gen = torch.Generator().manual_seed(30 + tp)
    shape = (4, 3)
    gate = _rand_bools(*shape, generator=gen)
    up = _rand_bools(*shape, generator=gen)
    local_rows = shape[0] // tp
    builder = ContributionTableBuilder()
    tid_gate = builder.add_tensor("gate_proj.weight", shape, torch.bfloat16)
    tid_up = builder.add_tensor("up_proj.weight", shape, torch.bfloat16)
    rank_bools = {}
    for rank in range(tp):
        local_gate = gate[rank * local_rows : (rank + 1) * local_rows]
        local_up = up[rank * local_rows : (rank + 1) * local_rows]
        local_fused = torch.cat([local_gate, local_up], dim=0).reshape(-1)
        rank_bools[rank] = local_fused
        gate_regions, up_regions = gated_mlp_regions(
            rank=rank,
            local_bit_offset=0,
            gate_shape=shape,
            up_shape=shape,
            tp_rank=rank,
            tp_size=tp,
        )
        builder.add_regions(tid_gate, gate_regions)
        builder.add_regions(tid_up, up_regions)
    table = builder.build()
    assert torch.equal(_assemble_bools(table, tid_gate, rank_bools), gate.reshape(-1))
    assert torch.equal(_assemble_bools(table, tid_up, rank_bools), up.reshape(-1))


@pytest.mark.parametrize("ep,etp", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_fused_gated_expert_regions_use_global_expert_ids(ep: int, etp: int):
    gen = torch.Generator().manual_seed(40 + ep * 10 + etp)
    num_experts, intermediate, hidden = 4, 4, 3
    hf_shape = (num_experts, 2 * intermediate, hidden)
    hf_bools = _rand_bools(*hf_shape, generator=gen)
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("experts.gate_up_proj", hf_shape, torch.bfloat16)

    local_experts = num_experts // ep
    rows_local = intermediate // etp
    rank_bools: dict[int, torch.Tensor] = {}
    for ep_rank in range(ep):
        for etp_rank in range(etp):
            rank = ep_rank * etp + etp_rank
            pieces = []
            for local_expert_id in range(local_experts):
                global_id = ep_rank * local_experts + local_expert_id
                expert_block = hf_bools[global_id]
                gate = expert_block[:intermediate]
                up = expert_block[intermediate:]
                gate_shard = gate[etp_rank * rows_local : (etp_rank + 1) * rows_local]
                up_shard = up[etp_rank * rows_local : (etp_rank + 1) * rows_local]
                local_shard = torch.cat([gate_shard, up_shard], dim=0).reshape(-1)
                base = sum(p.numel() for p in pieces)
                builder.add_regions(
                    tid,
                    fused_gated_expert_regions(
                        rank=rank,
                        local_bit_offset=base,
                        num_experts=num_experts,
                        intermediate_size=intermediate,
                        hidden_size=hidden,
                        ep_rank=ep_rank,
                        ep_size=ep,
                        etp_rank=etp_rank,
                        etp_size=etp,
                        local_expert_id=local_expert_id,
                    ),
                )
                pieces.append(local_shard)
            rank_bools[rank] = torch.cat(pieces)
    table = builder.build()
    assert torch.equal(_assemble_bools(table, tid, rank_bools), hf_bools.reshape(-1))


@pytest.mark.parametrize("shard_dim", [0, 1])
def test_fused_expert_regions_cover_grouped_tensor(shard_dim: int):
    gen = torch.Generator().manual_seed(50 + shard_dim)
    num_experts, out_dim, in_dim = 2, 4, 4
    hf_shape = (num_experts, out_dim, in_dim)
    hf_bools = _rand_bools(*hf_shape, generator=gen)
    ep, etp = 2, 2
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("experts.w", hf_shape, torch.bfloat16)
    rank_bools = {}
    for ep_rank in range(ep):
        for etp_rank in range(etp):
            rank = ep_rank * etp + etp_rank
            global_id = ep_rank * (num_experts // ep)
            local_full = hf_bools[global_id]
            if shard_dim == 0:
                local = local_full[etp_rank * (out_dim // etp) : (etp_rank + 1) * (out_dim // etp)]
            else:
                local = local_full[:, etp_rank * (in_dim // etp) : (etp_rank + 1) * (in_dim // etp)]
            rank_bools[rank] = local.reshape(-1)
            builder.add_regions(
                tid,
                fused_expert_regions(
                    rank=rank,
                    local_bit_offset=0,
                    num_experts=num_experts,
                    expert_shape=(out_dim, in_dim),
                    ep_rank=ep_rank,
                    ep_size=ep,
                    etp_rank=etp_rank,
                    etp_size=etp,
                    local_expert_id=0,
                    shard_dim=shard_dim,
                ),
            )
    table = builder.build()
    assert torch.equal(_assemble_bools(table, tid, rank_bools), hf_bools.reshape(-1))


def test_vocab_truncation_excludes_padding_rows():
    gen = torch.Generator().manual_seed(60)
    org_vocab, hidden, padded_vocab, tp = 10, 2, 12, 2
    hf = _rand_bools(org_vocab, hidden, generator=gen)
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("embed_tokens.weight", (org_vocab, hidden), torch.bfloat16)
    rank_bools = {}
    shard_rows = padded_vocab // tp
    for tp_rank in range(tp):
        start = tp_rank * shard_rows
        valid = max(0, min(shard_rows, org_vocab - start))
        local = torch.zeros(shard_rows, hidden, dtype=torch.bool)
        if valid:
            local[:valid] = hf[start : start + valid]
        # Mark padding rows: they must never be consumed by any region.
        local[valid:] = True
        rank_bools[tp_rank] = local.reshape(-1)
        builder.add_regions(
            tid,
            truncated_vocab_regions(
                rank=tp_rank,
                local_bit_offset=0,
                org_vocab_size=org_vocab,
                hidden_size=hidden,
                tp_rank=tp_rank,
                tp_size=tp,
                padded_vocab_size=padded_vocab,
            ),
        )
    table = builder.build()
    assembled = _assemble_bools(table, tid, rank_bools)
    assert torch.equal(assembled, hf.reshape(-1))
    # Last rank's padding bits are outside every block.
    used = set()
    for _r, local_offset, _h, length in table.iter_contiguous_blocks(tid):
        used.update(range(local_offset, local_offset + length))
    assert max(used) < shard_rows * hidden * (tp - 1) + 4 * hidden


def test_tied_outputs_share_regions_and_cover_both():
    gen = torch.Generator().manual_seed(70)
    shape = (3, 2)
    full = _rand_bools(*shape, generator=gen)
    builder = ContributionTableBuilder()
    tid_a = builder.add_tensor("embed.weight", shape, torch.bfloat16)
    tid_b = builder.add_tensor("head.weight", shape, torch.bfloat16)
    regions = direct_regions(0, 0, shape)
    builder.add_regions(tid_a, regions)
    builder.add_regions(tid_b, regions)
    table = builder.build()
    assert torch.equal(_assemble_bools(table, tid_a, {0: full.reshape(-1)}), full.reshape(-1))
    assert torch.equal(_assemble_bools(table, tid_b, {0: full.reshape(-1)}), full.reshape(-1))
    assert table.tensor(tid_a).hf_name == "embed.weight"
    assert table.tensor(tid_b).hf_name == "head.weight"


def test_static_full_send_tensor_has_no_regions_and_is_not_countable():
    builder = ContributionTableBuilder()
    tid = builder.add_tensor(
        "router.expert_bias",
        (4,),
        torch.float32,
        full_send_reason=FullSendReason.PERSISTENT_BUFFER,
    )
    table = builder.build()
    assert table.countable_tensor_ids() == ()
    assert not table.tensor(tid).countable
    bad = ContributionTableBuilder()
    bad_tid = bad.add_tensor(
        "router.tid2eid", (4,), torch.int32, full_send_reason=FullSendReason.PERSISTENT_BUFFER
    )
    bad.add_regions(bad_tid, direct_regions(0, 0, (4,)))
    with pytest.raises(ContributionError, match="must not have contributions"):
        bad.build()


def test_coverage_overlap_and_gap_are_detected():
    overlap = ContributionTableBuilder()
    tid = overlap.add_tensor("w", (5,), torch.bfloat16)
    overlap.add_regions(tid, direct_regions(0, 0, (4,)))
    overlap.add_regions(
        tid,
        (
            BitRegion(
                rank=1,
                local_bit_offset=0,
                hf_bit_offset=2,
                dims=(2,),
                local_strides=(1,),
                hf_strides=(1,),
            ),
        ),
    )
    with pytest.raises(ContributionError, match="overlapping"):
        overlap.build()

    gap = ContributionTableBuilder()
    tid = gap.add_tensor("w", (4,), torch.bfloat16)
    gap.add_regions(
        tid,
        (
            BitRegion(
                rank=0,
                local_bit_offset=0,
                hf_bit_offset=0,
                dims=(2,),
                local_strides=(1,),
                hf_strides=(1,),
            ),
            BitRegion(
                rank=0,
                local_bit_offset=2,
                hf_bit_offset=3,
                dims=(1,),
                local_strides=(1,),
                hf_strides=(1,),
            ),
        ),
    )
    with pytest.raises(ContributionError, match="uncovered"):
        gap.build()


def test_duplicate_tp_copy_overlaps_until_owner_selected():
    shape = (2, 2)
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("w", shape, torch.bfloat16)
    # Simulate two TP ranks both contributing the same replicated tensor.
    builder.add_regions(tid, direct_regions(0, 0, shape))
    builder.add_regions(tid, direct_regions(1, 0, shape))
    with pytest.raises(ContributionError, match="overlapping"):
        builder.build()


def test_non_contiguous_region_is_rejected():
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("w", (4,), torch.bfloat16)
    builder.add_regions(
        tid,
        (
            BitRegion(
                rank=0,
                local_bit_offset=0,
                hf_bit_offset=0,
                dims=(2, 2),
                local_strides=(2, 2),
                hf_strides=(2, 2),
            ),
        ),
    )
    with pytest.raises(ContributionError, match="contiguous|uncovered"):
        builder.build()


def test_region_table_tensor_id_must_be_aligned():
    from coda.delta_sync.contribution import OutputTensorSpec

    spec = OutputTensorSpec(tensor_id=1, hf_name="x", shape=(1,), dtype=torch.bfloat16)
    with pytest.raises(ContributionError, match="tensor_id"):
        ContributionTable(tensors=(spec,), regions=((),)).validate()

def test_gated_mlp_expert_hf_tensors_use_global_expert_ids_per_ep_rank():
    gen = torch.Generator().manual_seed(35)
    ep = 2
    num_experts, intermediate, hidden = 2, 2, 3
    # One HF tensor per (global expert, gate/up) name.
    refs = {}
    for expert_id in range(num_experts):
        for part in ("gate", "up"):
            refs[(expert_id, part)] = _rand_bools(intermediate, hidden, generator=gen)
    builder = ContributionTableBuilder()
    tids = {}
    for expert_id in range(num_experts):
        for part in ("gate", "up"):
            name = f"model.layers.0.mlp.experts.{expert_id}.{part}_proj.weight"
            tids[(expert_id, part)] = builder.add_tensor(name, (intermediate, hidden), torch.bfloat16)
    local_experts = num_experts // ep
    rank_bools = {}
    for ep_rank in range(ep):
        pieces = []
        base = 0
        for local_expert_id in range(local_experts):
            global_id = ep_rank * local_experts + local_expert_id
            gate = refs[(global_id, "gate")]
            up = refs[(global_id, "up")]
            local_fused = torch.cat([gate, up], dim=0).reshape(-1)
            gate_regions, up_regions = gated_mlp_regions(
                rank=ep_rank,
                local_bit_offset=base,
                gate_shape=(intermediate, hidden),
                up_shape=(intermediate, hidden),
                tp_rank=0,
                tp_size=1,
            )
            builder.add_regions(tids[(global_id, "gate")], gate_regions)
            builder.add_regions(tids[(global_id, "up")], up_regions)
            pieces.append(local_fused)
            base += local_fused.numel()
        rank_bools[ep_rank] = torch.cat(pieces)
    table = builder.build()
    for expert_id in range(num_experts):
        for part in ("gate", "up"):
            tid = tids[(expert_id, part)]
            assert torch.equal(
                _assemble_bools(table, tid, rank_bools),
                refs[(expert_id, part)].reshape(-1),
            )

