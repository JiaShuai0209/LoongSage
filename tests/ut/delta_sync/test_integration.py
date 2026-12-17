"""Tests for production delta-sync integration helpers (T7a).

Mapping references come from ``_bridge_reference.py`` (pinned Bridge
``MegatronParamMapping.reverse`` / ``GatedMLPMapping.megatron_to_hf``).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from coda.delta_sync.contribution import (
    ContributionError,
    ParallelCoords,
)
from coda.delta_sync.integration import (
    LocalBitBinding,
    ModelGeometry,
    TaskOutputContribution,
    build_delta_plan,
    build_full_plan,
    build_local_task_contributions,
    check_tracker_eligibility,
    combine_rank_contributions,
    describe_task_outputs,
    receiver_rules_digest,
)
from coda.delta_sync.receiver_rules import ReceiverRules
from coda.delta_sync.types import FullSendReason, TensorEncoding
from tests.ut.delta_sync import _bridge_reference as bridge_ref


def _mapping(cls_name: str, **attrs):
    cls = type(cls_name, (), {})
    obj = cls()
    for key, value in attrs.items():
        setattr(obj, key, value)
    return obj


def _task(mapping, local_shape, global_param_name="p.weight", *, dtype=torch.float32, **extra):
    param = (
        torch.zeros(local_shape, dtype=dtype)
        if local_shape is not None
        else None
    )
    task = SimpleNamespace(
        mapping=mapping,
        param_weight=param,
        param_name=global_param_name,
        global_param_name=global_param_name,
        pp_rank=0,
        weight_dtype=None,
        hf_output_specs=None,
        num_experts=None,
        shard_dim=None,
    )
    for key, value in extra.items():
        setattr(task, key, value)
    return task


def _assemble_bools(table, tensor_id, rank_bools):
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


def _build_table(
    tasks_by_rank,
    geometry,
    coords_by_rank,
    *,
    bindings_by_rank=None,
    rank_bools=None,
    receiver_rules=None,
    local_valid_ranges=None,
    local_out=None,
):
    contributions = {}
    bit_lengths = {}
    valid_ranges = {}
    generated_valid = dict(local_valid_ranges or {})
    for rank, tasks in tasks_by_rank.items():
        coords = coords_by_rank[rank]
        if bindings_by_rank is not None:
            bindings = bindings_by_rank[rank]
        elif rank_bools is not None:
            cursor = 2 + rank  # non-zero starting offset per rank
            bindings = {}
            ranges = []
            for index, task in enumerate(tasks):
                if task.param_weight is None:
                    continue
                numel = task.param_weight.numel()
                bindings[index] = LocalBitBinding(
                    param_range=(0, numel), local_bit_start=cursor
                )
                ranges.append((cursor, cursor + numel))
                cursor += numel + 1
            generated_valid[rank] = tuple(ranges)
        else:
            bindings = {}
        if rank not in generated_valid:
            generated_valid[rank] = tuple(
                (b.local_bit_start, b.local_bit_start + b.length)
                for b in bindings.values()
                if b.length > 0
            )
        contributions[rank] = build_local_task_contributions(
            tasks,
            geometry,
            rank=rank,
            coords=coords,
            bindings_by_task=bindings,
        )
        max_end = max((end for _, end in generated_valid[rank]), default=0)
        bit_lengths[rank] = max_end
        valid_ranges[rank] = tuple(generated_valid[rank])
        if rank_bools is not None:
            full = torch.zeros(max_end, dtype=torch.bool)
            for index, task in enumerate(tasks):
                binding = bindings.get(index)
                if binding is None:
                    continue
                numel = binding.length
                source = rank_bools[rank][index]
                assert source.numel() == numel, (source.numel(), numel)
                full[
                    binding.local_bit_start : binding.local_bit_start + numel
                ] = source.reshape(-1)
            if local_out is not None:
                local_out[rank] = full
    return combine_rank_contributions(
        contributions,
        local_bit_lengths=bit_lengths,
        local_valid_ranges=valid_ranges,
        receiver_rules=receiver_rules,
    )


def test_tracker_eligibility_reflects_all_preconditions():
    base = {
        "trainer": {"qat": False, "forward_only": False},
        "megatron": {
            "ddp_config": {"use_distributed_optimizer": True},
            "optimizer": {
                "optimizer_cpu_offload": False,
                "chunked_optimizer_state_offload": True,
            },
        },
    }
    assert check_tracker_eligibility(base).eligible
    for path, expected_detail in (
        ("trainer.qat", "qat"),
        ("megatron.ddp_config.use_distributed_optimizer", "not distributed optimizer"),
        ("megatron.optimizer.optimizer_cpu_offload", "optimizer_cpu_offload"),
        (
            "megatron.optimizer.chunked_optimizer_state_offload",
            "chunked_optimizer_state_offload disabled",
        ),
    ):
        cfg = {
            "trainer": dict(base["trainer"]),
            "megatron": {
                "ddp_config": dict(base["megatron"]["ddp_config"]),
                "optimizer": dict(base["megatron"]["optimizer"]),
            },
        }
        section, key = path.rsplit(".", 1)
        target = cfg
        for part in section.split("."):
            target = target[part]
        target[key] = not target[key]
        verdict = check_tracker_eligibility(cfg)
        assert not verdict.eligible
        assert verdict.reason is FullSendReason.TRACKER_UNAVAILABLE
        assert expected_detail in verdict.detail


def test_adapter_direct_mapping_with_nonzero_local_offset():
    geometry = ModelGeometry()
    rank = 0
    coords = ParallelCoords()
    mapping = _mapping("DirectMapping", hf_param="w.weight")
    task = _task(mapping, (2, 3))
    local_bools = torch.randint(0, 2, (6,), dtype=torch.uint8).bool()
    local_map = {}
    result = _build_table(
        {rank: [task]},
        geometry,
        {rank: coords},
        bindings_by_rank={
            rank: {0: LocalBitBinding(param_range=(0, 6), local_bit_start=4)}
        },
        rank_bools={rank: {0: local_bools}},
        local_valid_ranges={rank: ((4, 10),)},
        local_out=local_map,
    )
    assert result.table.tensor_count == 1
    assert result.table.tensor(0).full_send_reason is None
    assembled = _assemble_bools(result.table, 0, local_map)
    assert torch.equal(assembled, local_bools)


def test_adapter_replicated_mapping_uses_only_owner_copy():
    geometry = ModelGeometry()
    shape = (2, 2)
    numel = 4
    ranks = {0: (0, 0), 1: (1, 0), 2: (0, 1), 3: (1, 1)}
    tasks = {
        rank: [
            _task(
                _mapping(
                    "ReplicatedMapping",
                    hf_param="norm.weight",
                    tp_rank=tp,
                    tp_size=2,
                    ep_rank=0,
                    ep_size=1,
                    etp_rank=0,
                    etp_size=1,
                ),
                shape,
            )
        ]
        for rank, (tp, _pp) in ranks.items()
    }
    coords = {
        rank: ParallelCoords(tp_rank=tp, pp_rank=pp) for rank, (tp, pp) in ranks.items()
    }
    bindings = {
        rank: {0: LocalBitBinding(param_range=(0, numel), local_bit_start=0)}
        for rank in ranks
    }
    bools = {
        rank: {0: torch.randint(0, 2, shape, dtype=torch.uint8).bool()}
        for rank in ranks
    }
    inputs = {rank: bools[rank][0].clone() for rank in ranks}
    local_map = {}
    result = _build_table(
        tasks, geometry, coords, bindings_by_rank=bindings, rank_bools=bools,
        local_out=local_map,
    )
    regions = result.table.regions_for(0)
    assert {region.rank for region in regions} == {0}
    assembled = _assemble_bools(result.table, 0, local_map)
    assert torch.equal(assembled, inputs[0].reshape(-1))


@pytest.mark.parametrize(
    "kind,tp,local_shape,expected_shape,ref_dim",
    [
        ("ColumnParallelMapping", 2, (2, 3), (4, 3), 0),
        ("RowParallelMapping", 2, (3, 2), (3, 4), 1),
    ],
)
def test_adapter_sharded_mappings_match_reference_concat(
    kind, tp, local_shape, expected_shape, ref_dim
):
    geometry = ModelGeometry()
    tasks = {}
    coords = {}
    bools = {}
    for rank in range(tp):
        mapping = _mapping(
            kind,
            hf_param="linear.weight",
            tp_rank=rank,
            tp_size=tp,
            ep_rank=0,
            ep_size=1,
            etp_rank=0,
            etp_size=1,
        )
        tasks[rank] = [_task(mapping, local_shape)]
        coords[rank] = ParallelCoords(tp_rank=rank, pp_rank=0)
        bools[rank] = {
            0: torch.randint(0, 2, local_shape, dtype=torch.uint8).bool()
        }
    inputs = {rank: bools[rank][0].clone() for rank in range(tp)}
    local_map = {}
    result = _build_table(tasks, geometry, coords, rank_bools=bools, local_out=local_map)
    assert result.table.tensor(0).shape == expected_shape
    expected = torch.cat([inputs[rank] for rank in range(tp)], dim=ref_dim)
    assembled = _assemble_bools(result.table, 0, local_map)
    assert torch.equal(assembled, expected.reshape(-1))


def test_adapter_sharded_mapping_restricts_dp_shards():
    geometry = ModelGeometry()
    tp = 2
    local_shape = (2, 3)
    global_local_numel = 6
    tasks = {}
    coords = {}
    bindings = {}
    bools = {}
    # four ranks: (tp0, dp0), (tp0, dp1), (tp1, dp0), (tp1, dp1)
    # DP splits each TP shard's flat 6 elements into [0,3) and [3,6).
    rank = 0
    for dp in range(2):
        for tp_rank in range(tp):
            mapping = _mapping(
                "ColumnParallelMapping",
                hf_param="linear.weight",
                tp_rank=tp_rank,
                tp_size=tp,
                ep_rank=0,
                ep_size=1,
                etp_rank=0,
                etp_size=1,
            )
            tasks[rank] = [_task(mapping, local_shape)]
            coords[rank] = ParallelCoords(
                tp_rank=tp_rank, pp_rank=0, dp_cp_rank=dp, dp_cp_size=2
            )
            start = dp * 3
            bindings[rank] = {
                0: LocalBitBinding(param_range=(start, start + 3), local_bit_start=rank * 4)
            }
            bools[rank] = {0: torch.randint(0, 2, (3,), dtype=torch.uint8).bool()}
            rank += 1
    # valid ranges used for validation include gaps
    lvr = {r: ((r * 4, r * 4 + 3),) for r in range(4)}
    bit_lengths = {r: r * 4 + 3 for r in range(4)}
    contributions = {}
    for r in range(4):
        contributions[r] = build_local_task_contributions(
            tasks[r],
            geometry,
            rank=r,
            coords=coords[r],
            bindings_by_task=bindings[r],
        )
    result = combine_rank_contributions(
        contributions,
        local_bit_lengths=bit_lengths,
        local_valid_ranges=lvr,
    )
    expanded = {}
    for r in range(4):
        buf = torch.zeros(r * 4 + 3, dtype=torch.bool)
        buf[r * 4 : r * 4 + 3] = bools[r][0]
        expanded[r] = buf
    assembled = _assemble_bools(result.table, 0, expanded).reshape(local_shape[0] * 2, 3)
    # TP-local flat shards: rank tp0 dp0 -> [0:3], tp0 dp1 -> [3:6], etc.
    tp_shard = []
    for tp_rank in range(2):
        dp0 = bools[tp_rank][0]
        dp1 = bools[2 + tp_rank][0]
        tp_shard.append(torch.cat([dp0, dp1], dim=0))
    expected = torch.cat(tp_shard, dim=0).reshape(local_shape[0] * 2, 3)
    assert torch.equal(assembled, expected)


@pytest.mark.parametrize("output_gate", [False, True])
def test_adapter_qkv_matches_bridge_reference(output_gate):
    num_heads, num_query_groups, head_size, hidden_size = 4, 2, 2, 3
    provider = SimpleNamespace(
        num_attention_heads=num_heads,
        num_query_groups=num_query_groups,
        kv_channels=head_size,
        hidden_size=hidden_size,
        attention_output_gate=output_gate,
    )
    q_rows = num_heads * (2 if output_gate else 1) * head_size
    kv_rows = num_query_groups * head_size
    gen = torch.Generator().manual_seed(70 + int(output_gate))
    q = torch.randint(0, 2, (q_rows, hidden_size), generator=gen, dtype=torch.uint8).bool()
    k = torch.randint(0, 2, (kv_rows, hidden_size), generator=gen, dtype=torch.uint8).bool()
    v = torch.randint(0, 2, (kv_rows, hidden_size), generator=gen, dtype=torch.uint8).bool()
    merged = bridge_ref.merge_qkv_weights(provider, q, k, v)
    ref_q, ref_k, ref_v = bridge_ref.split_qkv_weights(provider, merged)

    tp = 2
    geometry = ModelGeometry(
        num_heads=num_heads,
        num_query_groups=num_query_groups,
        head_size=head_size,
        hidden_size=hidden_size,
        output_gate=output_gate,
    )
    tasks = {}
    coords = {}
    bools = {}
    rows_local = merged.shape[0] // tp
    for rank in range(tp):
        mapping = _mapping(
            "QKVMapping",
            hf_param={
                "q": "q_proj.weight",
                "k": "k_proj.weight",
                "v": "v_proj.weight",
            },
            tp_rank=rank,
            tp_size=tp,
            ep_rank=0,
            ep_size=1,
            etp_rank=0,
            etp_size=1,
        )
        local = merged[rank * rows_local : (rank + 1) * rows_local].contiguous()
        tasks[rank] = [_task(mapping, tuple(local.shape), param=local)]
        coords[rank] = ParallelCoords(tp_rank=rank, pp_rank=0)
        bools[rank] = {0: local.reshape(-1)}
    local_map = {}
    result = _build_table(tasks, geometry, coords, rank_bools=bools, local_out=local_map)
    assert result.table.tensor_count == 3
    assert [spec.hf_name for spec in result.table.tensors] == [
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
    ]
    assert torch.equal(_assemble_bools(result.table, 0, local_map), ref_q.reshape(-1))
    assert torch.equal(_assemble_bools(result.table, 1, local_map), ref_k.reshape(-1))
    assert torch.equal(_assemble_bools(result.table, 2, local_map), ref_v.reshape(-1))


@pytest.mark.parametrize("tp", [1, 2])
def test_adapter_gated_mlp_matches_bridge_reference(tp):
    gen = torch.Generator().manual_seed(80 + tp)
    shape = (4, 3)
    gate = torch.randint(0, 2, shape, generator=gen, dtype=torch.uint8).bool()
    up = torch.randint(0, 2, shape, generator=gen, dtype=torch.uint8).bool()
    shards = bridge_ref.gated_mlp_import_shards(gate, up, tp)
    ref_gate, ref_up = bridge_ref.gated_mlp_export_shards(shards)

    geometry = ModelGeometry()
    tasks = {}
    coords = {}
    bools = {}
    for rank in range(tp):
        mapping = bridge_ref.GatedMLPMappingReference(
            tp_size=tp,
            tp_rank=rank,
            megatron_param="mlp.linear_fc1.weight",
            hf_param={"gate": "gate_proj.weight", "up": "up_proj.weight"},
        )
        local = shards[rank].contiguous()
        tasks[rank] = [_task(mapping, tuple(local.shape), param=local)]
        coords[rank] = ParallelCoords(tp_rank=rank, pp_rank=0)
        bools[rank] = {0: local.reshape(-1)}
    local_map = {}
    result = _build_table(tasks, geometry, coords, rank_bools=bools, local_out=local_map)
    assert [spec.hf_name for spec in result.table.tensors] == [
        "gate_proj.weight",
        "up_proj.weight",
    ]
    assert torch.equal(_assemble_bools(result.table, 0, local_map), ref_gate.reshape(-1))
    assert torch.equal(_assemble_bools(result.table, 1, local_map), ref_up.reshape(-1))


@pytest.mark.parametrize("ep,etp", [(1, 1), (2, 1), (2, 2)])
def test_adapter_fused_gated_expert_uses_global_expert_ids(ep, etp):
    num_experts, intermediate, hidden = 4, 4, 3
    gen = torch.Generator().manual_seed(90 + ep * 10 + etp)
    hf_shape = (num_experts, 2 * intermediate, hidden)
    hf_bools = torch.randint(0, 2, hf_shape, generator=gen, dtype=torch.uint8).bool()
    geometry = ModelGeometry(num_experts=num_experts)
    local_experts = num_experts // ep
    rows_local = intermediate // etp
    tasks = {}
    coords = {}
    bools = {}
    for ep_rank in range(ep):
        for etp_rank in range(etp):
            rank = ep_rank * etp + etp_rank
            rank_tasks = []
            rank_bools = {}
            for local_expert_id in range(local_experts):
                global_id = ep_rank * local_experts + local_expert_id
                block = hf_bools[global_id]
                gate = block[:intermediate]
                up = block[intermediate:]
                gate_shard = gate[etp_rank * rows_local : (etp_rank + 1) * rows_local]
                up_shard = up[etp_rank * rows_local : (etp_rank + 1) * rows_local]
                local = torch.cat([gate_shard, up_shard], dim=0).contiguous()
                mapping = _mapping(
                    "FusedGatedExpertMapping",
                    hf_param="model.layers.0.mlp.experts.gate_up_proj",
                    tp_rank=etp_rank,
                    tp_size=etp,
                    ep_rank=ep_rank,
                    ep_size=ep,
                    etp_rank=etp_rank,
                    etp_size=etp,
                )
                rank_tasks.append(
                    _task(
                        mapping,
                        tuple(local.shape),
                        f"decoder.layers.0.mlp.experts.{global_id}.linear_fc1.weight",
                        param=local,
                    )
                )
                rank_bools[len(rank_tasks) - 1] = local.reshape(-1)
            tasks[rank] = rank_tasks
            coords[rank] = ParallelCoords(
                tp_rank=etp_rank, pp_rank=0, dp_cp_rank=ep_rank, dp_cp_size=ep
            )
            bools[rank] = rank_bools
    # Give every rank contiguous non-overlapping bit offsets via explicit bindings.
    bindings = {}
    lvr = {}
    bit_lengths = {}
    for rank, rank_tasks in tasks.items():
        cursor = 0
        per = {}
        ranges = []
        for index, task in enumerate(rank_tasks):
            numel = task.param_weight.numel()
            per[index] = LocalBitBinding(
                param_range=(0, numel), local_bit_start=cursor
            )
            ranges.append((cursor, cursor + numel))
            cursor += numel
        bindings[rank] = per
        lvr[rank] = tuple(ranges)
        bit_lengths[rank] = cursor
    contributions = {
        rank: build_local_task_contributions(
            tasks[rank],
            geometry,
            rank=rank,
            coords=coords[rank],
            bindings_by_task=bindings[rank],
        )
        for rank in tasks
    }
    result = combine_rank_contributions(
        contributions, local_bit_lengths=bit_lengths, local_valid_ranges=lvr
    )
    assert result.table.tensor_count == 1
    assert result.table.tensor(0).shape == hf_shape
    rank_full = {}
    for rank in tasks:
        total = bit_lengths[rank]
        buf = torch.zeros(total, dtype=torch.bool)
        for index, task in enumerate(tasks[rank]):
            binding = bindings[rank][index]
            numel = task.param_weight.numel()
            buf[binding.local_bit_start : binding.local_bit_start + numel] = bools[rank][index]
        rank_full[rank] = buf
    assembled = _assemble_bools(result.table, 0, rank_full)
    assert torch.equal(assembled, hf_bools.reshape(-1))


@pytest.mark.parametrize("shard_dim", [0, 1])
def test_adapter_fused_expert_mapping_covers_grouped_tensor(shard_dim):
    num_experts, out_dim, in_dim = 2, 4, 4
    ep, etp = 2, 2
    gen = torch.Generator().manual_seed(110 + shard_dim)
    hf_shape = (num_experts, out_dim, in_dim)
    hf_bools = torch.randint(0, 2, hf_shape, generator=gen, dtype=torch.uint8).bool()
    geometry = ModelGeometry(num_experts=num_experts)
    tasks = {}
    coords = {}
    bindings = {}
    bools = {}
    lvr = {}
    bit_lengths = {}
    rank = 0
    for ep_rank in range(ep):
        for etp_rank in range(etp):
            global_id = ep_rank * (num_experts // ep)
            full = hf_bools[global_id]
            if shard_dim == 0:
                local = full[
                    etp_rank * (out_dim // etp) : (etp_rank + 1) * (out_dim // etp)
                ]
            else:
                local = full[
                    :, etp_rank * (in_dim // etp) : (etp_rank + 1) * (in_dim // etp)
                ]
            local = local.contiguous()
            mapping = _mapping(
                "FusedExpertMapping",
                hf_param="model.layers.0.mlp.experts.down_proj"
                if shard_dim == 1
                else "model.layers.0.mlp.experts.up_proj",
                tp_rank=etp_rank,
                tp_size=etp,
                ep_rank=ep_rank,
                ep_size=ep,
                etp_rank=etp_rank,
                etp_size=etp,
            )
            task = _task(
                mapping,
                tuple(local.shape),
                f"decoder.layers.0.mlp.experts.{global_id}.linear_fc2.weight",
                param=local,
                shard_dim=shard_dim,
            )
            tasks[rank] = [task]
            coords[rank] = ParallelCoords(
                tp_rank=etp_rank, pp_rank=0, dp_cp_rank=ep_rank, dp_cp_size=ep
            )
            bindings[rank] = {
                0: LocalBitBinding(param_range=(0, local.numel()), local_bit_start=0)
            }
            bools[rank] = {0: local.reshape(-1)}
            lvr[rank] = ((0, local.numel()),)
            bit_lengths[rank] = local.numel()
            rank += 1
    contributions = {
        r: build_local_task_contributions(
            tasks[r],
            geometry,
            rank=r,
            coords=coords[r],
            bindings_by_task=bindings[r],
        )
        for r in tasks
    }
    result = combine_rank_contributions(
        contributions, local_bit_lengths=bit_lengths, local_valid_ranges=lvr
    )
    assert result.table.tensor_count == 1
    rank_bools = {r: bools[r][0] for r in tasks}
    assembled = _assemble_bools(result.table, 0, rank_bools)
    assert torch.equal(assembled, hf_bools.reshape(-1))


def test_adapter_truncated_vocab_excludes_padding_rows():
    org_vocab, hidden, padded_vocab, tp = 10, 2, 12, 2
    geometry = ModelGeometry(vocab_size=org_vocab)
    shard_rows = padded_vocab // tp
    tasks = {}
    coords = {}
    bools = {}
    expected_parts = []
    gen = torch.Generator().manual_seed(120)
    for rank in range(tp):
        local = torch.randint(
            0, 2, (shard_rows, hidden), generator=gen, dtype=torch.uint8
        ).bool()
        start = rank * shard_rows
        valid = max(0, min(shard_rows, org_vocab - start))
        expected_parts.append(local[:valid])
        mapping = _mapping(
            "TruncatedVocabMapping",
            hf_param="embed_tokens.weight",
            tp_rank=rank,
            tp_size=tp,
        )
        tasks[rank] = [_task(mapping, (shard_rows, hidden), param=local)]
        coords[rank] = ParallelCoords(tp_rank=rank, pp_rank=0)
        bools[rank] = {0: local.reshape(-1)}
    local_map = {}
    result = _build_table(tasks, geometry, coords, rank_bools=bools, local_out=local_map)
    spec = result.table.tensor(0)
    assert spec.shape == (org_vocab, hidden)
    assembled = _assemble_bools(result.table, 0, local_map)
    assert torch.equal(assembled, torch.cat(expected_parts, dim=0).reshape(-1))


def test_adapter_unknown_mapping_is_static_full_not_round_failure():
    geometry = ModelGeometry()
    unknown = _mapping("MysteryMapping", hf_param="mystery.weight")
    task = _task(
        unknown,
        (3, 2),
        hf_output_specs=[("mystery.weight", (3, 2), torch.bfloat16)],
    )
    coords = ParallelCoords()
    result = _build_table(
        {0: [task]},
        geometry,
        {0: coords},
        bindings_by_rank={0: {0: LocalBitBinding((0, 6), 0)}},
    )
    spec = result.table.tensor(0)
    assert spec.full_send_reason is FullSendReason.UNSUPPORTED_MAPPING
    assert result.table.regions_for(0) == ()
    assert result.mapping_types == ("MysteryMapping",)
    meta = SimpleNamespace(
        table_epoch=1,
        attempt_id=2,
        base_version=0,
        sync_mode="full",
    )
    plan = build_full_plan(result.table, meta, reason=FullSendReason.MANDATORY_RELOAD)
    assert plan.encoding_for(0) is TensorEncoding.FULL
    assert plan.reason_for(0) is FullSendReason.UNSUPPORTED_MAPPING


def test_adapter_permute_mapping_is_static_full():
    geometry = ModelGeometry()
    mapping = _mapping("ColumnParallelMapping", hf_param="x.weight", permute_dims=(1, 0))
    task = _task(
        mapping,
        (2, 3),
        hf_output_specs=[("x.weight", (4, 2), torch.float32)],
    )
    descs = describe_task_outputs(task, geometry, 0)
    assert len(descs) == 1
    assert descs[0].full_send_reason is FullSendReason.PERMUTE_TRANSFORM


def test_adapter_requires_and_enforces_local_valid_ranges():
    geometry = ModelGeometry()
    mapping = _mapping("DirectMapping", hf_param="w")
    task = _task(mapping, (2, 2))
    contributions = {
        0: build_local_task_contributions(
            [task],
            geometry,
            rank=0,
            coords=ParallelCoords(),
            bindings_by_task={0: LocalBitBinding((0, 4), 0)},
        )
    }
    with pytest.raises(ValueError, match="local_valid_ranges"):
        combine_rank_contributions(
            contributions,
            local_bit_lengths={0: 4},
            local_valid_ranges=None,
        )
    with pytest.raises(ContributionError):
        combine_rank_contributions(
            contributions,
            local_bit_lengths={0: 4},
            local_valid_ranges={0: ((0, 2),)},
        )
    ok = combine_rank_contributions(
        contributions,
        local_bit_lengths={0: 4},
        local_valid_ranges={0: ((0, 4),)},
    )
    assert ok.table.tensor_count == 1


def test_adapter_receiver_rules_mark_non_direct_static_and_force_full():
    geometry = ModelGeometry()
    tasks = {
        0: [
            _task(_mapping("DirectMapping", hf_param="a.weight"), (2, 2)),
            _task(_mapping("DirectMapping", hf_param="b.weight"), (2, 2)),
        ]
    }
    from coda.transfer_mesh.protocol import ManifestEntry, manifest_digest

    manifest = [
        ManifestEntry(0, "a.weight", (2, 2), "torch.float32"),
        ManifestEntry(1, "b.weight", (2, 2), "torch.float32"),
    ]
    rules = ReceiverRules(
        manifest_digest=manifest_digest(manifest),
        non_direct_tensor_ids=(1,),
        dependency_groups=((0, 1),),
    )
    contributions = build_local_task_contributions(
        tasks[0],
        geometry,
        rank=0,
        coords=ParallelCoords(),
        bindings_by_task={
            0: LocalBitBinding((0, 4), 0),
            1: LocalBitBinding((4, 8), 4),
        },
    )
    result = combine_rank_contributions(
        {0: contributions},
        local_bit_lengths={0: 8},
        local_valid_ranges={0: ((0, 8),)},
        receiver_rules=rules,
    )
    assert result.table.tensor(1).full_send_reason is FullSendReason.RECEIVER_NON_DIRECT
    assert result.table.regions_for(1) == ()
    assert [group.member_ids for group in result.groups] == [(0, 1)]
    assert receiver_rules_digest(rules) == receiver_rules_digest(
        ReceiverRules.from_dict(rules.to_dict())
    )

    # Even with changed bits, the dependency group forces both tensors FULL.
    table = result.table
    meta = SimpleNamespace(table_epoch=1, attempt_id=3, base_version=1, sync_mode="delta")
    tracker = SimpleNamespace(
        rank_bitmap=torch.zeros(1, dtype=torch.uint8),
        round_invalidated=False,
        fallback_shard_ids=set(),
    )

    class _FakeDist:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def is_initialized():
            return False

    # Avoid distributed; monkeypatch all_reduce to identity.
    import coda.delta_sync.plan as plan_mod
    from coda.delta_sync.plan import build_plan

    original = plan_mod.all_reduce_decision_inputs

    def fake_reduce(table_arg, local_counts, local_flags, round_invalidated, **kwargs):
        return plan_mod.DecisionInputs(
            changed_counts=tuple(int(x) for x in local_counts.tolist()),
            full_flags=tuple(bool(x) for x in local_flags.tolist()),
            round_invalidated=round_invalidated,
        )

    try:
        plan_mod.all_reduce_decision_inputs = fake_reduce
        built = build_plan(
            table,
            [1, 1],
            [False, False],
            groups=list(result.groups),
        )
    finally:
        plan_mod.all_reduce_decision_inputs = original
    assert built.encoding_for(0) is TensorEncoding.FULL
    assert built.encoding_for(1) is TensorEncoding.FULL
