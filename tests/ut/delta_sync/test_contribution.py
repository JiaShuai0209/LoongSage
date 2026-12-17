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
    shift_local_offsets,
    truncated_vocab_regions,
)
from coda.delta_sync.types import FullSendReason
from tests.ut.delta_sync import _bridge_reference as bridge_ref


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


def _qkv_provider(num_heads, num_query_groups, head_size, hidden_size, output_gate):
    from types import SimpleNamespace

    return SimpleNamespace(
        num_attention_heads=num_heads,
        num_query_groups=num_query_groups,
        kv_channels=head_size,
        hidden_size=hidden_size,
        attention_output_gate=output_gate,
    )


def _expected_qkv_shapes(
    num_heads, num_query_groups, head_size, hidden_size, output_gate, is_bias=False
):
    """Independent shape derivation (does not call qkv_hf_shapes)."""
    q_rows = num_heads * (2 if output_gate else 1) * head_size
    kv_rows = num_query_groups * head_size
    if is_bias:
        return (q_rows,), (kv_rows,), (kv_rows,)
    return (q_rows, hidden_size), (kv_rows, hidden_size), (kv_rows, hidden_size)


def test_qkv_hf_shapes_matches_independent_formula():
    for output_gate in (False, True):
        for is_bias in (False, True):
            shapes = qkv_hf_shapes(
                num_heads=4, num_query_groups=2, head_size=2,
                hidden_size=3, output_gate=output_gate, is_bias=is_bias,
            )
            assert shapes == _expected_qkv_shapes(
                4, 2, 2, 3, output_gate, is_bias=is_bias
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
    owner = ReplicatedOwner(tp_rank=0, pp_rank=0)
    ranks = list(range(pp))
    for rank in ranks:
        coords = ParallelCoords(tp_rank=0, pp_rank=rank, dp_cp_rank=0, dp_cp_size=1)
        builder.add_regions(
            tid,
            replicated_regions(
                rank, 0, numel, coords=coords, owner=owner
            ),
        )
    table = builder.build()
    rank_bools = {
        rank: full if rank == 0 else torch.zeros(numel, dtype=torch.bool)
        for rank in ranks
    }
    assert torch.equal(_assemble_bools(table, tid, rank_bools), full)
    non_owner_regions = [r for r in table.regions_for(tid) if r.rank != 0]
    assert non_owner_regions == []


def test_replicated_dedup_uses_tp_copy_and_pp_owner_and_dp_cp_slices():
    gen = torch.Generator().manual_seed(5)
    numel = 8
    full = _rand_bools(numel, generator=gen)
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("replicated", (numel,), torch.float32)
    owner = ReplicatedOwner(tp_rank=1, pp_rank=1)
    rank_bools = {}
    for tp_rank in range(2):
        for pp_rank in range(2):
            for dp_cp_rank in range(2):
                rank = tp_rank * 4 + pp_rank * 2 + dp_cp_rank
                coords = ParallelCoords(
                    tp_rank=tp_rank,
                    pp_rank=pp_rank,
                    dp_cp_rank=dp_cp_rank,
                    dp_cp_size=2,
                )
                start = dp_cp_rank * 4
                regions = replicated_regions(
                    rank,
                    0,
                    numel,
                    coords=coords,
                    owner=owner,
                    local_range=(start, start + 4),
                )
                builder.add_regions(tid, regions)
                rank_bools[rank] = full[start : start + 4]
    table = builder.build()
    assert torch.equal(_assemble_bools(table, tid, rank_bools), full)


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
    q_shape, k_shape, v_shape = _expected_qkv_shapes(
        num_heads, num_query_groups, head_size, hidden_size, output_gate
    )
    q = _rand_bools(*q_shape, generator=gen)
    k = _rand_bools(*k_shape, generator=gen)
    v = _rand_bools(*v_shape, generator=gen)
    provider = _qkv_provider(
        num_heads, num_query_groups, head_size, hidden_size, output_gate
    )
    merged = bridge_ref.merge_qkv_weights(provider, q, k, v)
    ref_q, ref_k, ref_v = bridge_ref.split_qkv_weights(provider, merged)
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
    q_shape, k_shape, v_shape = _expected_qkv_shapes(
        num_heads, num_query_groups, head_size, 1, False, is_bias=True
    )
    q = _rand_bools(*q_shape, generator=gen)
    k = _rand_bools(*k_shape, generator=gen)
    v = _rand_bools(*v_shape, generator=gen)
    provider = _qkv_provider(
        num_heads, num_query_groups, head_size, hidden_size=1, output_gate=False
    )
    merged = bridge_ref.merge_qkv_biases(provider, q, k, v).view(-1, 1)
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
    with pytest.raises(ContributionError, match="overlap"):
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
    with pytest.raises(ContributionError, match="overlap|uncovered"):
        gap.build()


def test_duplicate_tp_copy_overlaps_until_owner_selected():
    shape = (2, 2)
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("w", shape, torch.bfloat16)
    # Simulate two TP ranks both contributing the same replicated tensor.
    builder.add_regions(tid, direct_regions(0, 0, shape))
    builder.add_regions(tid, direct_regions(1, 0, shape))
    with pytest.raises(ContributionError, match="overlap"):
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
    with pytest.raises(ContributionError, match="stride|contiguous|uncovered|outside"):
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



# ---------------------------------------------------------------------------
# Independent reference (Bridge verbatim) and DP/bucket/combined coverage
# ---------------------------------------------------------------------------
import itertools as _itertools


def _dp_chunks(total: int, dp: int, cuts_factor: float = 0.37):
    """Deterministic uneven DP shard ranges that tend to cut mid-row."""
    raw = []
    cursor = 0
    for i in range(1, dp):
        cursor += max(1, int(total * cuts_factor * i / dp) + i)
        raw.append(min(total, cursor))
    bounds = [0, *sorted(set(raw)), total]
    # Ensure strict partition and drop empty segments.
    ends = []
    start = 0
    for end in bounds[1:]:
        if end <= start:
            continue
        ends.append((start, end))
        start = end
    if ends[-1][1] != total:
        ends[-1] = (ends[-1][0], total)
    return ends


def _assert_region_mapping_matches_ids(table, tensor_id, rank_ids, id_offset=0):
    spec = table.tensor(tensor_id)
    seen = [False] * spec.numel
    for region in table.regions_for(tensor_id):
        dims = [d for d in region.dims]
        if not dims:
            coords_iter = [()]
        else:
            coords_iter = _itertools.product(*(range(d) for d in region.dims))
        for coords in coords_iter:
            local = region.local_bit_offset + sum(
                i * s for i, s in zip(coords, region.local_strides)
            )
            hf = region.hf_bit_offset + sum(
                i * s for i, s in zip(coords, region.hf_strides)
            )
            assert int(rank_ids[region.rank][local].item()) == id_offset + hf
            assert not seen[hf]
            seen[hf] = True
    assert all(seen)


def _unique_ids(shape, start=0):
    numel = 1
    for dim in shape:
        numel *= dim
    return torch.arange(start, start + numel, dtype=torch.int64).reshape(shape)


@pytest.mark.parametrize("dp", [2, 4])
@pytest.mark.parametrize("output_gate", [False, True])
def test_qkv_tp_and_dp_chunks_mid_group_match_bridge(output_gate: bool, dp: int):
    gen = torch.Generator().manual_seed(200 + dp + int(output_gate) * 10)
    tp = 2
    num_heads, num_query_groups, head_size, hidden = 4, 2, 2, 3
    provider = _qkv_provider(num_heads, num_query_groups, head_size, hidden, output_gate)
    q_shape, k_shape, v_shape = _expected_qkv_shapes(
        num_heads, num_query_groups, head_size, hidden, output_gate
    )
    q = _rand_bools(*q_shape, generator=gen)
    k = _rand_bools(*k_shape, generator=gen)
    v = _rand_bools(*v_shape, generator=gen)
    merged = bridge_ref.merge_qkv_weights(provider, q, k, v)
    rows = merged.shape[0]
    local_rows = rows // tp
    rows_per_shard = local_rows * hidden
    builder = ContributionTableBuilder()
    tid_q = builder.add_tensor("q", q_shape, torch.bfloat16)
    tid_k = builder.add_tensor("k", k_shape, torch.bfloat16)
    tid_v = builder.add_tensor("v", v_shape, torch.bfloat16)
    rank_bools = {}
    for tp_rank in range(tp):
        shard_flat = merged[tp_rank * local_rows : (tp_rank + 1) * local_rows].reshape(-1)
        chunks = _dp_chunks(rows_per_shard, dp)
        for dp_rank, (start, end) in enumerate(chunks):
            rank = tp_rank * dp + dp_rank
            rank_bools[rank] = shard_flat[start:end]
            q_r, k_r, v_r = qkv_regions(
                rank=rank, local_bit_offset=0, tp_rank=tp_rank, tp_size=tp,
                num_heads=num_heads, num_query_groups=num_query_groups,
                head_size=head_size, hidden_size=hidden, output_gate=output_gate,
            )
            for regions, tid in ((q_r, tid_q), (k_r, tid_k), (v_r, tid_v)):
                sliced = restrict_regions_to_local_range(regions, start, end)
                builder.add_regions(tid, sliced)
    table = builder.build()
    assert torch.equal(_assemble_bools(table, tid_q, rank_bools), q.reshape(-1))
    assert torch.equal(_assemble_bools(table, tid_k, rank_bools), k.reshape(-1))
    assert torch.equal(_assemble_bools(table, tid_v, rank_bools), v.reshape(-1))


@pytest.mark.parametrize("dp", [2, 4])
def test_gated_mlp_tp_and_dp_chunks_cutting_gate_up_match_bridge(dp: int):
    gen = torch.Generator().manual_seed(220 + dp)
    tp = 2
    shape = (6, 3)
    gate = _rand_bools(*shape, generator=gen)
    up = _rand_bools(*shape, generator=gen)
    local_shards = bridge_ref.gated_mlp_import_shards(gate, up, tp)
    builder = ContributionTableBuilder()
    tid_gate = builder.add_tensor("gate", shape, torch.bfloat16)
    tid_up = builder.add_tensor("up", shape, torch.bfloat16)
    rank_bools = {}
    for tp_rank, shard in enumerate(local_shards):
        flat = shard.reshape(-1)
        chunks = _dp_chunks(flat.numel(), dp)
        for dp_rank, (start, end) in enumerate(chunks):
            rank = tp_rank * dp + dp_rank
            rank_bools[rank] = flat[start:end]
            gate_r, up_r = gated_mlp_regions(
                rank=rank, local_bit_offset=0, gate_shape=shape, up_shape=shape,
                tp_rank=tp_rank, tp_size=tp,
            )
            for regions, tid in ((gate_r, tid_gate), (up_r, tid_up)):
                builder.add_regions(
                    tid, restrict_regions_to_local_range(regions, start, end)
                )
    table = builder.build()
    assert torch.equal(_assemble_bools(table, tid_gate, rank_bools), gate.reshape(-1))
    assert torch.equal(_assemble_bools(table, tid_up, rank_bools), up.reshape(-1))


@pytest.mark.parametrize("dp", [2, 4])
def test_fused_gated_expert_ep_etp_and_dp_chunks_match_bridge(dp: int):
    gen = torch.Generator().manual_seed(240 + dp)
    num_experts, intermediate, hidden = 4, 4, 3
    ep, etp = 2, 2
    hf_shape = (num_experts, 2 * intermediate, hidden)
    hf_bools = _rand_bools(*hf_shape, generator=gen)
    local_experts = num_experts // ep
    # Reference local shards per (ep_rank, etp_rank): concatenate local experts.
    local_shard_flat = {}
    for ep_rank in range(ep):
        for etp_rank in range(etp):
            pieces = []
            for local_id in range(local_experts):
                gid = ep_rank * local_experts + local_id
                gate = hf_bools[gid, :intermediate]
                up = hf_bools[gid, intermediate:]
                shards = bridge_ref.gated_mlp_import_shards(gate, up, etp)
                pieces.append(shards[etp_rank].reshape(-1))
            local_shard_flat[(ep_rank, etp_rank)] = torch.cat(pieces)
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("experts.gate_up_proj", hf_shape, torch.bfloat16)
    rank_bools = {}
    for (ep_rank, etp_rank), flat in local_shard_flat.items():
        chunks = _dp_chunks(flat.numel(), dp)
        per_expert_bits = (2 * intermediate // etp) * hidden
        for dp_rank, (start, end) in enumerate(chunks):
            rank = (ep_rank * etp + etp_rank) * dp + dp_rank
            rank_bools[rank] = flat[start:end]
            all_regions = []
            for local_id in range(local_experts):
                base = local_id * per_expert_bits
                all_regions.extend(
                    fused_gated_expert_regions(
                        rank=rank, local_bit_offset=base,
                        num_experts=num_experts, intermediate_size=intermediate,
                        hidden_size=hidden, ep_rank=ep_rank, ep_size=ep,
                        etp_rank=etp_rank, etp_size=etp,
                        local_expert_id=local_id,
                    )
                )
            # restrict across all local expert regions at once
            sliced = restrict_regions_to_local_range(all_regions, start, end)
            builder.add_regions(tid, sliced)
    table = builder.build()
    assert torch.equal(_assemble_bools(table, tid, rank_bools), hf_bools.reshape(-1))


def test_synthetic_megatron_bucket_layout_with_padding_and_cross_param_shards():
    gen = torch.Generator().manual_seed(260)
    dp = 4
    # pad_param_start(64): A len 100 at 0, B len 40 at 128; bucket end 256 (lcm(4,128)).
    a_shape = (10, 10)
    b_shape = (5, 8)
    a = _rand_bools(*a_shape, generator=gen)
    b = _rand_bools(*b_shape, generator=gen)
    bucket_bits = 256
    shard_bits = bucket_bits // dp
    assert shard_bits == 64
    param_layout = [("a", a, a_shape, 0), ("b", b, b_shape, 128)]
    builder = ContributionTableBuilder()
    tids = {
        "a": builder.add_tensor("a", a_shape, torch.bfloat16),
        "b": builder.add_tensor("b", b_shape, torch.bfloat16),
    }
    rank_bool_lists = {rank: torch.zeros(shard_bits, dtype=torch.bool) for rank in range(dp)}
    # Fill padding bits with ones to ensure they are ignored by regions.
    for rank in range(dp):
        rank_bool_lists[rank][:] = True
    for name, full, shape, bucket_start in param_layout:
        regions = direct_regions(0, bucket_start, shape)
        flat = full.reshape(-1)
        for rank in range(dp):
            shard_start = rank * shard_bits
            shard_end = shard_start + shard_bits
            loc_start = max(bucket_start, shard_start)
            loc_end = min(bucket_start + flat.numel(), shard_end)
            if loc_start >= loc_end:
                continue
            rank_bool_lists[rank][loc_start - shard_start : loc_end - shard_start] = flat[
                loc_start - bucket_start : loc_end - bucket_start
            ]
        for rank in range(dp):
            shard_start = rank * shard_bits
            sliced = restrict_regions_to_local_range(
                regions, shard_start, shard_start + shard_bits
            )
            sliced = tuple(replace(r, rank=rank) for r in sliced)
            # restrict offsets are relative to slice start and local offsets were
            # absolute bucket offsets shifted by bucket_start; rebase by -shard_start.
            fixed = tuple(
                replace(r, local_bit_offset=r.local_bit_offset) for r in sliced
            )
            # restrict already returns local offset relative to shard_start because
            # start_bit was shard_start and local offsets were bucket coordinates.
            builder.add_regions(tids[name], fixed)
    table = builder.build(local_bit_lengths={rank: shard_bits for rank in range(dp)})
    rank_bitmaps = {r: bitmap_pack(bits) for r, bits in rank_bool_lists.items()}
    # Verify cross-param shard: A is split between DP shard 0 and 1 at bucket bit 64.
    assert rank_bool_lists[0][0] == a.reshape(-1)[0]
    assert rank_bool_lists[1][0] == a.reshape(-1)[64]
    assert torch.equal(rank_bool_lists[2][:40], b.reshape(-1))
    assembled_a = _assemble_bools_packed(table, tids["a"], rank_bitmaps)
    assembled_b = _assemble_bools_packed(table, tids["b"], rank_bitmaps)
    assert torch.equal(assembled_a, a.reshape(-1))
    assert torch.equal(assembled_b, b.reshape(-1))


def bitmap_pack(bits: torch.Tensor) -> torch.Tensor:
    from coda.delta_sync import bitmap

    return bitmap.pack_bools(bits)


def _assemble_bools_packed(table, tensor_id, rank_packed):
    from coda.delta_sync import bitmap

    rank_bools = {
        r: bitmap.unpack_bools(p, p.numel() * 8) for r, p in rank_packed.items()
    }
    return _assemble_bools(table, tensor_id, rank_bools)


def test_local_bounds_checked_against_bucket_bit_length():
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("w", (8,), torch.bfloat16)
    builder.add_regions(tid, direct_regions(0, 4, (8,)))  # local [4, 12)
    with pytest.raises(ContributionError, match="exceeds rank 0 bucket"):
        builder.build(local_bit_lengths={0: 8})
    table = builder.build(local_bit_lengths={0: 12})
    assert table.tensor_count == 1


def test_full_tp_pp_ep_etp_dp_combination_builds_and_covers():
    gen = torch.Generator().manual_seed(280)
    tp, pp, ep, etp, dp = 2, 2, 2, 2, 2
    builder = ContributionTableBuilder()
    rank_bools = {}

    # (1) Replicated tensor across TP x PP x DP/CP.
    rep_numel = 4
    rep_owner = ReplicatedOwner(tp_rank=1, pp_rank=1)
    rep_tid = builder.add_tensor("rep", (rep_numel,), torch.float32)
    rep_ref = _rand_bools(rep_numel, generator=gen)
    for t in range(tp):
        for p in range(pp):
            for d in range(dp):
                rank = t * 4 + p * 2 + d
                coords = ParallelCoords(
                    tp_rank=t, pp_rank=p, dp_cp_rank=d, dp_cp_size=dp
                )
                start = d * (rep_numel // dp)
                builder.add_regions(
                    rep_tid,
                    replicated_regions(
                        rank, 0, rep_numel, coords=coords, owner=rep_owner,
                        local_range=(start, start + rep_numel // dp),
                    ),
                )
                rank_bools[rank] = rep_ref[start : start + rep_numel // dp]

    # (2) Column-parallel tensor across TP x DP with a fixed PP stage.
    col_shape = (4, 3)
    col_tid = builder.add_tensor("col", col_shape, torch.bfloat16)
    col_ref = _rand_bools(*col_shape, generator=gen)
    for t in range(tp):
        for d in range(dp):
            rank = 8 + t * dp + d
            local_rows = col_shape[0] // tp
            regions = sharded_regions(
                rank=rank, local_bit_offset=0, hf_shape=col_shape, shard_dim=0,
                tp_rank=t, tp_size=tp,
            )
            local_flat = col_ref[t * local_rows : (t + 1) * local_rows].reshape(-1)
            chunks = _dp_chunks(local_flat.numel(), dp)
            (start, end) = chunks[d]
            builder.add_regions(
                col_tid, restrict_regions_to_local_range(regions, start, end)
            )
            rank_bools[rank] = local_flat[start:end]

    # (3) Expert tensor across EP x ETP x DP.
    num_experts, intermediate, hidden = 2, 2, 2
    hf_shape = (num_experts, 2 * intermediate, hidden)
    exp_tid = builder.add_tensor("exp", hf_shape, torch.bfloat16)
    exp_ref = _rand_bools(*hf_shape, generator=gen)
    base_rank = 16
    for e in range(ep):
        for k in range(etp):
            for d in range(dp):
                rank = base_rank + (e * etp + k) * dp + d
                local_experts = num_experts // ep
                pieces = []
                for local_id in range(local_experts):
                    gid = e * local_experts + local_id
                    gate = exp_ref[gid, :intermediate]
                    up = exp_ref[gid, intermediate:]
                    ref_local = bridge_ref.gated_mlp_import_shards(gate, up, etp)[k]
                    pieces.append(ref_local.reshape(-1))
                rank_flat = torch.cat(pieces)
                chunks = _dp_chunks(rank_flat.numel(), dp)
                (start, end) = chunks[d]
                all_regions = []
                per_expert_bits = (2 * intermediate // etp) * hidden
                for local_id in range(local_experts):
                    all_regions.extend(
                        fused_gated_expert_regions(
                            rank=rank,
                            local_bit_offset=local_id * per_expert_bits,
                            num_experts=num_experts,
                            intermediate_size=intermediate,
                            hidden_size=hidden,
                            ep_rank=e, ep_size=ep, etp_rank=k, etp_size=etp,
                            local_expert_id=local_id,
                        )
                    )
                builder.add_regions(
                    exp_tid, restrict_regions_to_local_range(all_regions, start, end)
                )
                rank_bools[rank] = rank_flat[start:end]

    table = builder.build()
    assert torch.equal(_assemble_bools(table, rep_tid, rank_bools), rep_ref.reshape(-1))
    assert torch.equal(_assemble_bools(table, col_tid, rank_bools), col_ref.reshape(-1))
    assert torch.equal(_assemble_bools(table, exp_tid, rank_bools), exp_ref.reshape(-1))


def _check_qkv_unique_id_oracle(geometry=qkv_regions):
    num_heads, num_query_groups, head_size, hidden = 4, 2, 2, 3
    output_gate = True
    tp = 2
    provider = _qkv_provider(
        num_heads, num_query_groups, head_size, hidden, output_gate
    )
    q_shape, k_shape, v_shape = _expected_qkv_shapes(
        num_heads, num_query_groups, head_size, hidden, output_gate
    )
    q_numel = q_shape[0] * q_shape[1]
    k_numel = k_shape[0] * k_shape[1]
    v_numel = v_shape[0] * v_shape[1]
    q_base, k_base, v_base = 0, q_numel, q_numel + k_numel
    q_ids = _unique_ids(q_shape, q_base)
    k_ids = _unique_ids(k_shape, k_base)
    v_ids = _unique_ids(v_shape, v_base)
    merged_ids = bridge_ref.merge_qkv_weights(provider, q_ids, k_ids, v_ids)
    rows_per_rank = merged_ids.shape[0] // tp
    builder = ContributionTableBuilder()
    q_tid = builder.add_tensor("q", q_shape, torch.bfloat16)
    k_tid = builder.add_tensor("k", k_shape, torch.bfloat16)
    v_tid = builder.add_tensor("v", v_shape, torch.bfloat16)
    rank_ids = {}
    for tp_rank in range(tp):
        local = merged_ids[
            tp_rank * rows_per_rank : (tp_rank + 1) * rows_per_rank
        ].reshape(-1)
        rank_ids[tp_rank] = local
        q_r, k_r, v_r = geometry(
            rank=tp_rank,
            local_bit_offset=0,
            tp_rank=tp_rank,
            tp_size=tp,
            num_heads=num_heads,
            num_query_groups=num_query_groups,
            head_size=head_size,
            hidden_size=hidden,
            output_gate=output_gate,
        )
        builder.add_regions(q_tid, q_r)
        builder.add_regions(k_tid, k_r)
        builder.add_regions(v_tid, v_r)
    table = builder.build()
    _assert_region_mapping_matches_ids(table, q_tid, rank_ids, q_base)
    _assert_region_mapping_matches_ids(table, k_tid, rank_ids, k_base)
    _assert_region_mapping_matches_ids(table, v_tid, rank_ids, v_base)


def _check_gated_mlp_unique_id_oracle(geometry=gated_mlp_regions):
    gate_shape = (4, 3)
    gate_numel = gate_shape[0] * gate_shape[1]
    gate_base, up_base = 0, gate_numel
    gate_ids = _unique_ids(gate_shape, gate_base)
    up_ids = _unique_ids(gate_shape, up_base)
    tp = 2
    shards = bridge_ref.gated_mlp_import_shards(gate_ids, up_ids, tp)
    exported_gate, exported_up = bridge_ref.gated_mlp_export_shards(shards)
    assert torch.equal(exported_gate, gate_ids)
    assert torch.equal(exported_up, up_ids)
    builder = ContributionTableBuilder()
    gate_tid = builder.add_tensor("gate", gate_shape, torch.bfloat16)
    up_tid = builder.add_tensor("up", gate_shape, torch.bfloat16)
    rank_ids = {}
    for tp_rank, shard in enumerate(shards):
        rank_ids[tp_rank] = shard.reshape(-1)
        gate_r, up_r = geometry(
            rank=tp_rank,
            local_bit_offset=0,
            gate_shape=gate_shape,
            up_shape=gate_shape,
            tp_rank=tp_rank,
            tp_size=tp,
        )
        builder.add_regions(gate_tid, gate_r)
        builder.add_regions(up_tid, up_r)
    table = builder.build()
    _assert_region_mapping_matches_ids(table, gate_tid, rank_ids, gate_base)
    _assert_region_mapping_matches_ids(table, up_tid, rank_ids, up_base)


def test_unique_id_oracle_qkv_gated_mlp_and_experts_match_bridge_reference():
    _check_qkv_unique_id_oracle()
    _check_gated_mlp_unique_id_oracle()


def test_unique_id_oracle_rejects_swapped_kv_and_gate_up_outputs():
    def swapped_kv(*args, **kwargs):
        q_r, k_r, v_r = qkv_regions(*args, **kwargs)
        return q_r, v_r, k_r

    def swapped_gate_up(*args, **kwargs):
        gate_r, up_r = gated_mlp_regions(*args, **kwargs)
        return up_r, gate_r

    with pytest.raises(AssertionError):
        _check_qkv_unique_id_oracle(geometry=swapped_kv)
    with pytest.raises(AssertionError):
        _check_gated_mlp_unique_id_oracle(geometry=swapped_gate_up)


def test_unique_id_fused_gated_expert_uses_bridge_ep_names():
    num_experts, intermediate, hidden = 4, 2, 2
    ep, etp = 2, 2
    hf_shape = (num_experts, 2 * intermediate, hidden)
    hf_ids = _unique_ids(hf_shape)
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("experts.gate_up_proj", hf_shape, torch.bfloat16)
    local_experts = num_experts // ep
    rank_ids = {}
    for ep_rank in range(ep):
        for etp_rank in range(etp):
            rank = ep_rank * etp + etp_rank
            pieces = []
            base = 0
            for local_id in range(local_experts):
                megatron_param = f"experts.{ep_rank * local_experts + local_id}.gate_up"
                hf_param_name = f"experts.{local_id}.gate_up"
                ref = bridge_ref.GatherFromEpRanksReference(
                    megatron_param=megatron_param,
                    ep_size=ep,
                    num_experts_per_rank=local_experts,
                )
                names = ref.gathered_expert_param_names(hf_param_name)
                gid = int(names[ep_rank].split("experts.")[1].split(".")[0])
                assert gid == ep_rank * local_experts + local_id
                gate_ids = hf_ids[gid, :intermediate]
                up_ids = hf_ids[gid, intermediate:]
                local_shard = bridge_ref.gated_mlp_import_shards(
                    gate_ids, up_ids, etp
                )[etp_rank]
                pieces.append(local_shard.reshape(-1))
                builder.add_regions(
                    tid,
                    fused_gated_expert_regions(
                        rank=rank, local_bit_offset=base,
                        num_experts=num_experts, intermediate_size=intermediate,
                        hidden_size=hidden, ep_rank=ep_rank, ep_size=ep,
                        etp_rank=etp_rank, etp_size=etp,
                        local_expert_id=local_id,
                    ),
                )
                base += local_shard.numel()
            rank_ids[rank] = torch.cat(pieces)
    table = builder.build()
    _assert_region_mapping_matches_ids(table, tid, rank_ids)

def test_local_valid_ranges_reject_region_crossing_bucket_padding():
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("w", (4,), torch.bfloat16)
    builder.add_regions(tid, direct_regions(0, 8, (4,)))  # [8, 12)
    with pytest.raises(ContributionError, match="valid range"):
        builder.build(
            local_bit_lengths={0: 22},
            local_valid_ranges={0: ((0, 9), (16, 22))},
        )


def test_local_valid_ranges_reject_region_crossing_adjacent_bucket_boundary():
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("w", (8,), torch.bfloat16)
    builder.add_regions(tid, direct_regions(0, 4, (8,)))  # [4, 12) crosses 8
    with pytest.raises(ContributionError, match="valid range"):
        builder.build(
            local_bit_lengths={0: 16},
            local_valid_ranges={0: ((0, 8), (8, 16))},
        )


def test_local_valid_ranges_accept_region_ending_at_last_valid_bit():
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("w", (6,), torch.bfloat16)
    builder.add_regions(tid, direct_regions(0, 16, (6,)))  # [16, 22)
    table = builder.build(
        local_bit_lengths={0: 22},
        local_valid_ranges={0: ((0, 9), (16, 22))},
    )
    assert table.regions[0][0].local_max_end == 22


def test_local_valid_ranges_reject_region_crossing_shard_range_boundary():
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("w", (2,), torch.bfloat16)
    builder.add_regions(tid, direct_regions(0, 4, (2,)))  # [4, 6) crosses 5
    with pytest.raises(ContributionError, match="valid range"):
        builder.build(
            local_bit_lengths={0: 9},
            local_valid_ranges={0: ((0, 5), (5, 9))},
        )
