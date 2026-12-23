"""Tests for production delta-sync integration helpers (T7a).

Mapping references come from ``_bridge_reference.py`` (pinned Bridge
``MegatronParamMapping.reverse`` / ``GatedMLPMapping.megatron_to_hf``).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from coda.delta_sync.contribution import (
    ContributionError,
    ParallelCoords,
)
from coda.delta_sync.receiver_rules import ReceiverRules, receiver_rules_digest
from coda.delta_sync.round_runner import build_delta_plan, build_full_plan
from coda.delta_sync.contribution import qkv_hf_shapes
from coda.delta_sync.table_adapter import (
    ModelGeometry,
    TaskOutputContribution,
    build_local_task_contributions,
    combine_rank_contributions,
    describe_task_outputs,
)
from coda.delta_sync.tracker_attach import LocalBitBinding, check_tracker_eligibility
from coda.delta_sync.types import FullSendReason, TensorEncoding
from coda.transfer_mesh.protocol import TransferMode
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


def _full_config(mode="C"):
    return {
        "trainer": {"qat": False, "forward_only": False},
        "megatron": {
            "ddp_config": {"use_distributed_optimizer": True},
            "optimizer": {
                "optimizer_cpu_offload": False,
                "chunked_optimizer_state_offload": True,
            },
        },
        "rollout": {"use_fault_tolerance": False},
        "colocate": False,
        "fully_async": {"enable": False},
        "transfer_mesh": {
            "delta_sync": {
                "mode": mode,
                "timeout": 10.0,
                "dense_fallback_byte_ratio": 0.8,
                "index_encoding": True,
                "periodic_full_interval": 10,
            }
        },
    }


def test_tracker_eligibility_reflects_all_preconditions_and_mode():
    base = _full_config("C")
    assert check_tracker_eligibility(base).eligible
    # Only mode C may attach a tracker; A never does.
    verdict = check_tracker_eligibility(_full_config("A"))
    assert not verdict.eligible
    assert verdict.reason is FullSendReason.DELTA_DISABLED
    assert "A" in verdict.detail
    with pytest.raises(ValueError, match="expected A or C"):
        check_tracker_eligibility(_full_config("B"))
    for path, expected_detail in (
        ("trainer.qat", "qat"),
        ("trainer.forward_only", "forward_only"),
        ("megatron.ddp_config.use_distributed_optimizer", "not distributed optimizer"),
        ("megatron.optimizer.optimizer_cpu_offload", "optimizer_cpu_offload"),
        (
            "megatron.optimizer.chunked_optimizer_state_offload",
            "chunked_optimizer_state_offload disabled",
        ),
    ):
        cfg = _full_config("C")
        section, key = path.rsplit(".", 1)
        target = cfg
        for part in section.split("."):
            target = target[part]
        target[key] = not target[key]
        verdict = check_tracker_eligibility(cfg)
        assert not verdict.eligible
        assert verdict.reason is FullSendReason.TRACKER_UNAVAILABLE
        assert expected_detail in verdict.detail


def test_initialize_delta_tracker_only_for_mode_c():
    from coda.delta_sync.tracker_attach import initialize_delta_tracker

    calls = []

    class _FakeOptimizer:
        def __init__(self):
            self.hook_registrations = 0

    sentinel = object()

    def factory(optimizer):
        calls.append(optimizer)
        return SimpleNamespace(tracker=sentinel, attached="attached")

    opt = _FakeOptimizer()
    result = initialize_delta_tracker(
        _full_config("A"), opt, attached_factory=factory
    )
    assert result.mode.value == "A"
    assert result.tracker is None
    assert result.reason is FullSendReason.DELTA_DISABLED
    assert calls == []
    assert opt.hook_registrations == 0

    opt_c = _FakeOptimizer()
    result_c = initialize_delta_tracker(
        _full_config("C"), opt_c, attached_factory=factory
    )
    assert result_c.tracker is sentinel
    assert calls == [opt_c]

    # mode C but ineligible optimizer config: no tracker/hooks either
    cfg_qat = _full_config("C")
    cfg_qat["trainer"]["qat"] = True
    calls.clear()
    result_qat = initialize_delta_tracker(
        cfg_qat, _FakeOptimizer(), attached_factory=factory
    )
    assert result_qat.tracker is None
    assert result_qat.reason is FullSendReason.TRACKER_UNAVAILABLE
    assert calls == []


def test_delta_coords_propagates_parallel_state_errors(monkeypatch):
    from coda.delta_sync.tracker_attach import delta_coords

    class _BrokenParallelState:
        def get_data_parallel_group(self, with_context_parallel=False):
            raise RuntimeError("dp group missing")

    class _Dist:
        @staticmethod
        def get_rank(group=None):
            return 0

        @staticmethod
        def get_world_size(group=None):
            return 1

    with pytest.raises(RuntimeError, match="dp group missing"):
        delta_coords(_BrokenParallelState(), _Dist())

    class _GoodParallelState:
        def get_data_parallel_group(self, with_context_parallel=False):
            return "dp_cp"

        def get_tensor_model_parallel_rank(self):
            return 1

        def get_pipeline_model_parallel_rank(self):
            return 2

    class _GoodDist:
        @staticmethod
        def get_rank(group=None):
            return 3

        @staticmethod
        def get_world_size(group=None):
            return 4

    coords = delta_coords(_GoodParallelState(), _GoodDist())
    assert coords == ParallelCoords(
        tp_rank=1, pp_rank=2, dp_cp_rank=3, dp_cp_size=4
    )


class _FakeHeader:
    def __init__(self, entries):
        self.entries = entries

    def lookup(self, name):
        return self.entries.get(name)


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


def _contributions_with_header(tasks, geometry, header, rank=0):
    return build_local_task_contributions(
        tasks,
        geometry,
        rank=rank,
        coords=ParallelCoords(),
        bindings_by_task={
            0: LocalBitBinding((0, 6), 0),
        },
        checkpoint_header=header,
    )


def test_adapter_unknown_mapping_uses_checkpoint_header_shape_and_dtype():
    geometry = ModelGeometry()
    unknown = _mapping("MysteryMapping", hf_param="mystery.weight")
    task = _task(unknown, (3, 2))
    header = _FakeHeader({"mystery.weight": ((5, 7), torch.bfloat16)})
    contributions = build_local_task_contributions(
        [task],
        geometry,
        rank=0,
        coords=ParallelCoords(),
        bindings_by_task={0: LocalBitBinding((0, 6), 0)},
        checkpoint_header=header,
    )
    result = combine_rank_contributions(
        {0: contributions},
        local_bit_lengths={0: 6},
        local_valid_ranges={0: ((0, 6),)},
    )
    spec = result.table.tensor(0)
    assert spec.shape == (5, 7)
    assert spec.dtype == torch.bfloat16
    assert spec.full_send_reason is FullSendReason.UNSUPPORTED_MAPPING
    assert result.table.regions_for(0) == ()
    assert result.mapping_types == ("MysteryMapping",)
    meta = SimpleNamespace(
        table_epoch=1, attempt_id=2, base_version=0, sync_mode="full"
    )
    plan = build_full_plan(result.table, meta, reason=FullSendReason.MANDATORY_RELOAD)
    assert plan.encoding_for(0) is TensorEncoding.FULL
    assert plan.reason_for(0) is FullSendReason.UNSUPPORTED_MAPPING


def test_adapter_unknown_mapping_missing_header_name_raises_and_falls_back_to_a():
    from coda.delta_sync.table_adapter import select_weight_sync_capability
    from coda.delta_sync.safetensors_header import MappingShapeUnavailable

    geometry = ModelGeometry()
    task = _task(_mapping("MysteryMapping", hf_param="mystery.weight"), (3, 2))
    empty_header = _FakeHeader({})
    with pytest.raises(MappingShapeUnavailable):
        build_local_task_contributions(
            [task],
            geometry,
            rank=0,
            coords=ParallelCoords(),
            bindings_by_task={0: LocalBitBinding((0, 6), 0)},
            checkpoint_header=empty_header,
        )
    cap = select_weight_sync_capability(
        _full_config("C"), [task], geometry, empty_header
    )
    assert cap.mode is TransferMode.A
    assert cap.full_send_reason is FullSendReason.UNSUPPORTED_MAPPING

    known_header = _FakeHeader({"mystery.weight": ((3, 2), torch.float32)})
    cap_ok = select_weight_sync_capability(
        _full_config("C"), [task], geometry, known_header
    )
    assert cap_ok.mode.value == "C"
    assert cap_ok.full_send_reason is None

    # Mode A/B never needs the header.
    cap_a = select_weight_sync_capability(
        _full_config("A"), [task], geometry, None
    )
    assert cap_a.mode.value == "A"
    assert cap_a.full_send_reason is FullSendReason.DELTA_DISABLED

    from coda.delta_sync.table_adapter import resolve_global_weight_sync_mode
    from coda.delta_sync.reports import WeightSyncCapability

    ok_caps = [
        WeightSyncCapability(mode=TransferMode.C),
        WeightSyncCapability(mode=TransferMode.C),
    ]
    global_ok = resolve_global_weight_sync_mode(TransferMode.C, ok_caps)
    assert global_ok.mode is TransferMode.C
    mixed = [
        WeightSyncCapability(mode=TransferMode.C),
        WeightSyncCapability(
            mode=TransferMode.A,
            full_send_reason=FullSendReason.UNSUPPORTED_MAPPING,
            detail="missing",
        ),
    ]
    global_a = resolve_global_weight_sync_mode(TransferMode.C, mixed)
    assert global_a.mode is TransferMode.A
    assert global_a.full_send_reason is FullSendReason.UNSUPPORTED_MAPPING
    assert resolve_global_weight_sync_mode(TransferMode.A, []).mode is TransferMode.A


def _AutoMappingStub(megatron_param, hf_param, detected):
    """Mimics Bridge AutoMapping before its lazy delegate is materialized."""
    return _AutoMappingImpl(megatron_param, hf_param, detected)


class _AutoMappingImpl:
    def __init__(self, megatron_param, hf_param, detected):
        self.megatron_param = megatron_param
        self.hf_param = hf_param
        self._mapping = None
        self._detected_type = None
        self.permute_dims = None
        self._detected = detected
        self.tp_rank = 0
        self.tp_size = 1
        self.pp_size = 1
        self._detect_calls = 0

    def _detect_parallelism_type(self, module):
        self._detect_calls += 1
        result = self._detected(type(module).__name__, self.megatron_param)
        if isinstance(result, Exception):
            raise result
        return result

    def _get_or_create_mapping(self, parallelism_type):
        raise AssertionError("must not materialize a delegate mapping")


_AutoMappingImpl.__name__ = "AutoMapping"


def _auto_module(name):
    return type(name, (), {"__init__": lambda self: None})()


def test_adapter_automapping_detects_kind_from_module_without_mutating_mapping():
    geometry = ModelGeometry()
    table = {
        "RowParallelLinear": "row",
        "TENorm": "replicated",
        "TELayerNormColumnParallelLinear": "column",
    }

    def detect(module_type, megatron_param):
        if module_type == "MysteryLinear":
            return ValueError("unknown module")
        if module_type == "TELayerNormColumnParallelLinear":
            # Bridge's fused-module rule: layer_norm weights replicated, rest column
            if megatron_param.endswith(("layer_norm_weight", "layer_norm_bias")):
                return "replicated"
            return "column"
        return table[module_type]

    # column / row / replicated through the pure detect helper
    for module_type, hf_param, local_shape, expected_kind, expected_shape in (
        ("RowParallelLinear", "o.weight", (3, 2), "row", (3, 2)),
        ("TENorm", "norm.weight", (4,), "replicated", (4,)),
        (
            "TELayerNormColumnParallelLinear",
            "fc.weight",
            (2, 3),
            "column",
            (2, 3),
        ),
    ):
        mapping = _AutoMappingStub("p.weight", hf_param, detect)
        task = _task(mapping, local_shape, megatron_module=_auto_module(module_type))
        descs = describe_task_outputs(task, geometry, 0)
        assert len(descs) == 1
        assert descs[0].kind == expected_kind
        assert descs[0].shape == expected_shape
        assert descs[0].full_send_reason is None
        assert mapping._mapping is None and mapping._detected_type is None
        assert mapping._detect_calls == 1

    # fused layer-norm linear: layer_norm_weight -> replicated, weight -> column
    fused_ln = _AutoMappingStub("p.layer_norm_weight", "ln.weight", detect)
    ln_task = _task(
        fused_ln, (4,), megatron_module=_auto_module("TELayerNormColumnParallelLinear")
    )
    assert describe_task_outputs(ln_task, geometry, 0)[0].kind == "replicated"
    fused_w = _AutoMappingStub("p.weight", "fc.weight", detect)
    w_task = _task(
        fused_w, (2, 3), megatron_module=_auto_module("TELayerNormColumnParallelLinear")
    )
    assert describe_task_outputs(w_task, geometry, 0)[0].kind == "column"

    # unknown module or ValueError from detection stays static FULL
    unknown = _AutoMappingStub("p.weight", "x.weight", detect)
    unknown_task = _task(
        unknown, (2, 3), megatron_module=_auto_module("MysteryLinear")
    )
    header = _FakeHeader({"x.weight": ((2, 3), torch.float32)})
    desc = describe_task_outputs(
        unknown_task, geometry, 0, checkpoint_header=header
    )[0]
    assert desc.full_send_reason is FullSendReason.UNSUPPORTED_MAPPING
    assert desc.shape == (2, 3)

    # missing module or PP > 1 stays static FULL (ranks cannot disagree)
    no_module = _AutoMappingStub("p.weight", "x.weight", detect)
    no_module_task = _task(no_module, (2, 3), megatron_module=None)
    assert (
        describe_task_outputs(
            no_module_task, geometry, 0, checkpoint_header=header
        )[0].full_send_reason
        is FullSendReason.UNSUPPORTED_MAPPING
    )
    pp_mapping = _AutoMappingStub("p.weight", "x.weight", detect)
    pp_mapping.pp_size = 2
    pp_task = _task(
        pp_mapping, (2, 3), megatron_module=_auto_module("RowParallelLinear")
    )
    assert (
        describe_task_outputs(pp_task, geometry, 0, checkpoint_header=header)[0]
        .full_send_reason
        is FullSendReason.UNSUPPORTED_MAPPING
    )
    assert pp_mapping._detect_calls == 0


def test_adapter_automapping_detect_attribute_or_type_error_is_static_full():
    geometry = ModelGeometry()
    header = _FakeHeader({"x.weight": ((2, 3), torch.float32)})
    for exc in (AttributeError("no parallel_mode"), TypeError("bad module")):
        mapping = _AutoMappingStub("p.weight", "x.weight", lambda _t, _p, e=exc: e)
        task = _task(
            mapping, (2, 3), megatron_module=_auto_module("TELinear")
        )
        desc = describe_task_outputs(task, geometry, 0, checkpoint_header=header)[0]
        assert desc.full_send_reason is FullSendReason.UNSUPPORTED_MAPPING


def test_model_geometry_prefers_nested_text_config():
    nested = SimpleNamespace(
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        hidden_size=5120,
        vocab_size=248320,
        dtype=torch.bfloat16,
    )
    outer = SimpleNamespace(
        text_config=nested,
        vocab_size=None,
        tie_word_embeddings=False,
    )
    geometry = ModelGeometry.from_config(outer)
    assert geometry.num_heads == 24
    assert geometry.num_query_groups == 4
    assert geometry.head_size == 256
    assert geometry.hidden_size == 5120
    assert geometry.vocab_size == 248320
    assert geometry.default_dtype is torch.bfloat16
    # flat configs keep working unchanged
    flat = ModelGeometry.from_config(
        SimpleNamespace(num_attention_heads=32, num_key_value_heads=8, hidden_size=2560, vocab_size=151936)
    )
    assert (flat.num_heads, flat.num_query_groups, flat.head_size, flat.vocab_size) == (
        32, 8, 80, 151936,
    )


def test_adapter_automapping_materialized_delegate_keeps_legacy_path():
    geometry = ModelGeometry()
    mapping = _AutoMappingStub("p.weight", "o.weight", lambda _t, _p: "row")
    mapping._mapping = _mapping("RowParallelMapping", hf_param="o.weight", tp_rank=0, tp_size=1)
    mapping._detected_type = "RowParallelMapping"
    task = _task(mapping, (3, 2))
    desc = describe_task_outputs(task, geometry, 0)[0]
    assert desc.kind == "row"
    assert mapping._detect_calls == 0


def test_model_geometry_reads_attn_output_gate_under_text_config():
    nested = SimpleNamespace(
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        hidden_size=5120,
        vocab_size=248320,
        attn_output_gate=True,
        dtype=torch.bfloat16,
    )
    outer = SimpleNamespace(text_config=nested)
    geometry = ModelGeometry.from_config(outer)
    assert geometry.output_gate is True
    q, k, v = qkv_hf_shapes(
        num_heads=geometry.num_heads,
        num_query_groups=geometry.num_query_groups,
        head_size=geometry.head_size,
        hidden_size=geometry.hidden_size,
        output_gate=geometry.output_gate,
    )
    assert q == (12288, 5120)
    assert k == (1024, 5120)
    assert v == (1024, 5120)
    # Explicit attention_output_gate wins; default stays False.
    assert ModelGeometry.from_config(SimpleNamespace()).output_gate is False
    assert ModelGeometry.from_config(
        SimpleNamespace(attention_output_gate=True)
    ).output_gate is True


def _gdn_config(hidden, qk_hd, v_hd, nqh, nvh):
    return SimpleNamespace(
        hidden_size=hidden,
        linear_key_head_dim=qk_hd,
        linear_value_head_dim=v_hd,
        linear_num_key_heads=nqh,
        linear_num_value_heads=nvh,
    )


def _gdn_mapping(cls_name, config, tp_rank, tp_size, hf_param):
    cls = type(cls_name, (), {})
    obj = cls()
    obj.tp_rank = tp_rank
    obj.tp_size = tp_size
    obj.hf_param = hf_param
    obj._get_config = lambda module: config
    return obj


_GDN_CASES = [
    (2, 128, 128, 16, 48, 1),
    (2, 128, 128, 16, 48, 2),
    (2, 128, 128, 16, 48, 4),
    (3, 2, 3, 4, 8, 1),
    (3, 2, 3, 4, 8, 2),
    (3, 2, 3, 4, 8, 4),
]


@pytest.mark.parametrize("hidden,qk_hd,v_hd,nqh,nvh,tp", _GDN_CASES)
def test_adapter_gdn_linear_separate_matches_bridge_reference(
    hidden, qk_hd, v_hd, nqh, nvh, tp
):
    config = _gdn_config(hidden, qk_hd, v_hd, nqh, nvh)
    qk_dim = qk_hd * nqh
    v_dim = v_hd * nvh
    local_rows = 2 * (qk_dim // tp) + 2 * (v_dim // tp) + 2 * (nvh // tp)
    gen = torch.Generator().manual_seed(110 + tp)
    shards = [
        torch.randint(0, 2, (local_rows, hidden), generator=gen, dtype=torch.uint8).bool()
        for _ in range(tp)
    ]
    ref_qkv, ref_z, ref_b, ref_a = bridge_ref.gdn_linear_separate_export_shards(
        config, shards
    )
    prefix = "model.language_model.layers.0.linear_attn."
    hf_param = {
        "qkv": prefix + "in_proj_qkv.weight",
        "z": prefix + "in_proj_z.weight",
        "b": prefix + "in_proj_b.weight",
        "a": prefix + "in_proj_a.weight",
    }
    tasks, coords, bools = {}, {}, {}
    for rank in range(tp):
        mapping = _gdn_mapping("GDNLinearMappingSeparate", config, rank, tp, hf_param)
        local = shards[rank].contiguous()
        tasks[rank] = [
            _task(
                mapping,
                tuple(local.shape),
                "decoder.layers.0.self_attention.in_proj.weight",
                megatron_module=object(),
            )
        ]
        coords[rank] = ParallelCoords(tp_rank=rank, pp_rank=0)
        bools[rank] = {0: local.reshape(-1)}
    local_map = {}
    result = _build_table(
        tasks, ModelGeometry(), coords, rank_bools=bools, local_out=local_map
    )
    assert [spec.hf_name for spec in result.table.tensors] == [
        hf_param["qkv"], hf_param["z"], hf_param["b"], hf_param["a"],
    ]
    assert result.table.tensor(0).shape == (2 * qk_dim + v_dim, hidden)
    assert result.table.tensor(1).shape == (v_dim, hidden)
    assert result.table.tensor(2).shape == (nvh, hidden)
    assert result.table.tensor(3).shape == (nvh, hidden)
    for tid, ref in enumerate((ref_qkv, ref_z, ref_b, ref_a)):
        assert torch.equal(
            _assemble_bools(result.table, tid, local_map), ref.reshape(-1)
        )


@pytest.mark.parametrize("hidden,qk_hd,v_hd,nqh,nvh,tp", _GDN_CASES)
def test_adapter_gdn_linear_fused_matches_bridge_reference(
    hidden, qk_hd, v_hd, nqh, nvh, tp
):
    config = _gdn_config(hidden, qk_hd, v_hd, nqh, nvh)
    qk_dim = qk_hd * nqh
    v_dim = v_hd * nvh
    local_rows = 2 * (qk_dim // tp) + 2 * (v_dim // tp) + 2 * (nvh // tp)
    gen = torch.Generator().manual_seed(120 + tp)
    shards = [
        torch.randint(0, 2, (local_rows, hidden), generator=gen, dtype=torch.uint8).bool()
        for _ in range(tp)
    ]
    ref_qkvz, ref_ba = bridge_ref.gdn_linear_export_shards(config, shards)
    prefix = "model.layers.0.linear_attn."
    hf_param = {
        "qkvz": prefix + "in_proj_qkvz.weight",
        "ba": prefix + "in_proj_ba.weight",
    }
    tasks, coords, bools = {}, {}, {}
    for rank in range(tp):
        mapping = _gdn_mapping("GDNLinearMapping", config, rank, tp, hf_param)
        local = shards[rank].contiguous()
        tasks[rank] = [
            _task(
                mapping,
                tuple(local.shape),
                "decoder.layers.0.self_attention.in_proj.weight",
                megatron_module=object(),
            )
        ]
        coords[rank] = ParallelCoords(tp_rank=rank, pp_rank=0)
        bools[rank] = {0: local.reshape(-1)}
    local_map = {}
    result = _build_table(
        tasks, ModelGeometry(), coords, rank_bools=bools, local_out=local_map
    )
    assert [spec.hf_name for spec in result.table.tensors] == [
        hf_param["qkvz"], hf_param["ba"],
    ]
    assert result.table.tensor(0).shape == (2 * qk_dim + 2 * v_dim, hidden)
    assert result.table.tensor(1).shape == (2 * nvh, hidden)
    for tid, ref in enumerate((ref_qkvz, ref_ba)):
        assert torch.equal(
            _assemble_bools(result.table, tid, local_map), ref.reshape(-1)
        )


@pytest.mark.parametrize("hidden,qk_hd,v_hd,nqh,nvh,tp", _GDN_CASES)
def test_adapter_gdn_conv1d_matches_bridge_reference(
    hidden, qk_hd, v_hd, nqh, nvh, tp
):
    config = _gdn_config(hidden, qk_hd, v_hd, nqh, nvh)
    qk_dim = qk_hd * nqh
    v_dim = v_hd * nvh
    kernel = 4
    local_rows = 2 * (qk_dim // tp) + v_dim // tp
    gen = torch.Generator().manual_seed(130 + tp)
    shards = [
        torch.randint(
            0, 2, (local_rows, 1, kernel), generator=gen, dtype=torch.uint8
        ).bool()
        for _ in range(tp)
    ]
    ref = bridge_ref.gdn_conv1d_export_shards(config, shards)
    hf_name = "model.language_model.layers.0.linear_attn.conv1d.weight"
    tasks, coords, bools = {}, {}, {}
    for rank in range(tp):
        mapping = _gdn_mapping("GDNConv1dMapping", config, rank, tp, hf_name)
        local = shards[rank].contiguous()
        tasks[rank] = [
            _task(
                mapping,
                tuple(local.shape),
                "decoder.layers.0.self_attention.conv1d.weight",
                megatron_module=object(),
            )
        ]
        coords[rank] = ParallelCoords(tp_rank=rank, pp_rank=0)
        bools[rank] = {0: local.reshape(-1)}
    local_map = {}
    result = _build_table(
        tasks, ModelGeometry(), coords, rank_bools=bools, local_out=local_map
    )
    assert [spec.hf_name for spec in result.table.tensors] == [hf_name]
    assert result.table.tensor(0).shape == (2 * qk_dim + v_dim, 1, kernel)
    assert torch.equal(_assemble_bools(result.table, 0, local_map), ref.reshape(-1))


def test_adapter_gdn_without_config_stays_static_full():
    config = _gdn_config(3, 2, 3, 4, 8)
    prefix = "model.language_model.layers.0.linear_attn."
    hf_param = {
        "qkv": prefix + "in_proj_qkv.weight",
        "z": prefix + "in_proj_z.weight",
        "b": prefix + "in_proj_b.weight",
        "a": prefix + "in_proj_a.weight",
    }
    mapping = _gdn_mapping("GDNLinearMappingSeparate", config, 0, 1, hf_param)
    task = _task(mapping, (2 * 8 + 2 * 24 + 2 * 8, 3), "decoder.layers.0.self_attention.in_proj.weight")
    header = _FakeHeader({name: ((3, 3), torch.float32) for name in hf_param.values()})
    descs = describe_task_outputs(task, ModelGeometry(), 0, checkpoint_header=header)
    assert len(descs) == 4
    assert all(d.full_send_reason is FullSendReason.OWNER_UNKNOWN for d in descs)
    assert all(d.shape == (3, 3) for d in descs)
    # module present but local shape inconsistent with config -> static FULL
    task_bad = _task(
        mapping, (7, 3), "decoder.layers.0.self_attention.in_proj.weight",
        megatron_module=object(),
    )
    descs_bad = describe_task_outputs(task_bad, ModelGeometry(), 0, checkpoint_header=header)
    assert all(d.full_send_reason is FullSendReason.OWNER_UNKNOWN for d in descs_bad)


def test_bridge_reference_gdn_matches_real_bridge():
    pm = pytest.importorskip("megatron.bridge.models.conversion.param_mapping")
    config = _gdn_config(4, 2, 3, 4, 8)
    tp = 2
    qk_dim = 2 * 4
    v_dim = 3 * 8
    local_rows = 2 * (qk_dim // tp) + 2 * (v_dim // tp) + 2 * (8 // tp)
    gen = torch.Generator().manual_seed(140)
    in_proj = torch.randn(tp * local_rows, 4, generator=gen)
    qkvz_ref, ba_ref = bridge_ref.split_gdn_linear_weights(config, in_proj, tp_size=tp)
    qkvz_real, ba_real = pm.split_gdn_linear_weights(config, in_proj, tp_size=tp)
    assert torch.equal(qkvz_ref, qkvz_real) and torch.equal(ba_ref, ba_real)
    sep_ref = bridge_ref._split_gdn_grouped_to_separate(config, qkvz_ref, ba_ref)
    sep_real = pm._split_gdn_grouped_to_separate(config, qkvz_real, ba_real)
    for a, b in zip(sep_ref, sep_real):
        assert torch.equal(a, b)
    merged_ref = bridge_ref.merge_gdn_linear_weights(config, qkvz_ref, ba_ref, tp_size=tp)
    merged_real = pm.merge_gdn_linear_weights(config, qkvz_ref, ba_ref, tp_size=tp)
    assert torch.equal(merged_ref, merged_real)
    # GDNConv1dMapping.get_shard_idx local slices match the [q; k; v] layout
    mapping = SimpleNamespace(tp_size=tp)
    qk_local = qk_dim // tp
    v_local = v_dim // tp
    idx = pm.GDNConv1dMapping.get_shard_idx(mapping, config, local_tp=True)
    assert [t.tolist() for t in idx] == [
        list(range(qk_local)),
        list(range(qk_local, 2 * qk_local)),
        list(range(2 * qk_local, 2 * qk_local + v_local)),
    ]


def test_adapter_permute_mapping_is_static_full_from_header():
    geometry = ModelGeometry()
    mapping = _mapping(
        "ColumnParallelMapping", hf_param="x.weight", permute_dims=(1, 0)
    )
    task = _task(mapping, (2, 3))
    header = _FakeHeader({"x.weight": ((4, 2), torch.float32)})
    descs = describe_task_outputs(task, geometry, 0, checkpoint_header=header)
    assert len(descs) == 1
    assert descs[0].shape == (4, 2)
    assert descs[0].dtype == torch.float32
    assert descs[0].full_send_reason is FullSendReason.PERMUTE_TRANSFORM


def test_safetensors_header_index_reads_only_header():
    import json
    import struct
    import tempfile

    from coda.delta_sync.safetensors_header import SafetensorsHeaderIndex

    def write_shard(path, tensors):
        header = {
            name: {"dtype": dtype, "shape": list(shape), "data_offsets": [0, 0]}
            for name, (dtype, shape) in tensors.items()
        }
        raw = json.dumps(header).encode()
        path.write_bytes(struct.pack("<Q", len(raw)) + raw)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_shard(
            root / "a.safetensors",
            {
                "a.weight": ("BF16", (4, 3)),
                "b.weight": ("F32", (2,)),
            },
        )
        index = SafetensorsHeaderIndex(root)
        assert index.lookup("a.weight") == ((4, 3), torch.bfloat16)
        assert index.lookup("b.weight") == ((2,), torch.float32)
        assert index.lookup("missing.weight") is None

        single = SafetensorsHeaderIndex(root / "a.safetensors")
        assert single.lookup("a.weight") == ((4, 3), torch.bfloat16)

        # index.json path
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"x.weight": "a.safetensors"}})
        )
        indexed = SafetensorsHeaderIndex(root)
        assert indexed.lookup("a.weight") is None
        assert indexed.lookup("x.weight") is None
        write_shard(root / "b.safetensors", {"x.weight": ("F16", (5, 5))})
        (root / "model.safetensors.index.json").write_text(
            json.dumps(
                {"weight_map": {"x.weight": "b.safetensors", "a.weight": "a.safetensors"}}
            )
        )
        indexed2 = SafetensorsHeaderIndex(root)
        assert indexed2.lookup("x.weight") == ((5, 5), torch.float16)
        assert indexed2.lookup("a.weight") == ((4, 3), torch.bfloat16)


def test_unknown_mapping_header_shape_full_send_captures_bitwise():
    from coda.delta_sync.round_runner import run_packed_round
    from coda.delta_sync.types import FullSendReason
    from coda.transfer_mesh.protocol import SyncMode

    geometry = ModelGeometry()
    task = _task(_mapping("MysteryMapping", hf_param="mystery.weight"), (3, 2))
    header = _FakeHeader({"mystery.weight": ((2, 2), torch.float32)})
    contributions = build_local_task_contributions(
        [task],
        geometry,
        rank=0,
        coords=ParallelCoords(),
        bindings_by_task={0: LocalBitBinding((0, 6), 0)},
        checkpoint_header=header,
    )
    built = combine_rank_contributions(
        {0: contributions},
        local_bit_lengths={0: 6},
        local_valid_ranges={0: ((0, 6),)},
    )
    meta = SimpleNamespace(
        table_epoch=1,
        attempt_id=2,
        base_version=0,
        target_version=1,
        sync_mode="full",
        protocol_version=3,
        delta_enabled=True,
        audit=False,
        mode="C",
    )
    plan = build_full_plan(built.table, meta, reason=FullSendReason.MANDATORY_RELOAD)
    from coda.delta_sync.round_runner import build_round_control

    control = build_round_control(built.table, plan, meta)

    class _FakeChannel:
        def __init__(self):
            self.full = []

        def broadcast_round_control(self, control):
            self.control = control

        def send_full(self, *, tensor_id, name, tensor):
            self.full.append((tensor_id, name, tensor.clone()))

        def send_end(self):
            pass

        def get_byte_stats(self):
            from coda.transfer_mesh.channel import ByteStats

            stats = ByteStats()
            for _, _, tensor in self.full:
                stats.logical_payload_bytes[TensorEncoding.FULL] += (
                    tensor.numel() * tensor.element_size()
                )
            return stats

    value = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    channel = _FakeChannel()
    report, stats, names = run_packed_round(
        lambda: iter([("mystery.weight", value.clone())]),
        built.table,
        plan,
        None,
        channel,
        control,
        rank=0,
        world_size=1,
        reorder_rank=0,
        group=None,
        is_broadcast_source=True,
        mapping_types=built.mapping_types,
    )
    assert report.success, report.error
    assert stats.full_tensors == 1
    assert names == {"mystery.weight"}
    assert channel.full[0][2].view(torch.int32).tolist() == value.view(torch.int32).tolist()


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


def test_tracker_unavailable_table_marks_all_outputs_static_full():
    from coda.delta_sync.table_adapter import build_table_or_fallback

    geometry = ModelGeometry()
    mapping = _mapping(
        "ColumnParallelMapping",
        hf_param="linear.weight",
        tp_rank=0,
        tp_size=1,
        ep_rank=0,
        ep_size=1,
        etp_rank=0,
        etp_size=1,
    )
    task = _task(mapping, (2, 3))
    result, error = build_table_or_fallback(
        [task],
        geometry,
        rank=0,
        world_size=1,
        group=None,
        bindings_by_task={},
        coords=ParallelCoords(tp_rank=0),
        local_bit_length=0,
        local_valid_ranges=(),
        static_full_reason=FullSendReason.TRACKER_UNAVAILABLE,
    )
    assert error is None and result is not None
    spec = result.table.tensor(0)
    assert spec.full_send_reason is FullSendReason.TRACKER_UNAVAILABLE
    assert result.table.regions_for(0) == ()
    meta = SimpleNamespace(
        table_epoch=1, attempt_id=2, base_version=0, sync_mode="delta"
    )
    plan = build_full_plan(result.table, meta)
    assert plan.encoding_for(0) is TensorEncoding.FULL
    assert plan.reason_for(0) is FullSendReason.TRACKER_UNAVAILABLE

    delta_session_plan = build_delta_plan(
        result.table,
        None,
        meta,
        rank=0,
        group=None,
        force_full_reason=FullSendReason.TRACKER_UNAVAILABLE,
    )
    assert delta_session_plan.encoding_for(0) is TensorEncoding.FULL
    assert delta_session_plan.reason_for(0) is FullSendReason.TRACKER_UNAVAILABLE


def test_tracker_unavailable_delta_session_encodes_every_tensor_full():
    geometry = ModelGeometry()
    ranks = [0, 1]
    tasks = {
        rank: [
            _task(
                _mapping(
                    "DirectMapping",
                    hf_param="first.weight",
                    tp_rank=rank,
                    tp_size=2,
                    ep_rank=0,
                    ep_size=1,
                    etp_rank=0,
                    etp_size=1,
                ),
                (2, 2),
            ),
            _task(
                _mapping(
                    "DirectMapping",
                    hf_param="second.weight",
                    tp_rank=rank,
                    tp_size=2,
                    ep_rank=0,
                    ep_size=1,
                    etp_rank=0,
                    etp_size=1,
                ),
                (2, 2),
            ),
        ]
        for rank in ranks
    }
    coords = {rank: ParallelCoords(tp_rank=rank) for rank in ranks}
    bindings = {
        rank: {
            0: LocalBitBinding(param_range=(0, 4), local_bit_start=0),
            1: LocalBitBinding(param_range=(0, 4), local_bit_start=4),
        }
        for rank in ranks
    }
    result = _build_table(tasks, geometry, coords, bindings_by_rank=bindings)
    meta = SimpleNamespace(
        table_epoch=1, attempt_id=2, base_version=0, sync_mode="delta"
    )
    plan = build_delta_plan(
        result.table,
        None,
        meta,
        rank=0,
        group=None,
        force_full_reason=FullSendReason.TRACKER_UNAVAILABLE,
    )
    assert result.table.tensor_count == 2
    assert all(enc is TensorEncoding.FULL for enc in plan.encodings)
    assert all(
        plan.reason_for(tid) is FullSendReason.TRACKER_UNAVAILABLE
        for tid in range(result.table.tensor_count)
    )


def test_broad_exception_handlers_restricted_to_report_and_wait_boundaries():
    import ast

    root = Path(__file__).resolve().parents[3]
    allowed = {
        "coda/delta_sync/tracker_attach.py": set(),
        "coda/delta_sync/table_adapter.py": set(),
        "coda/delta_sync/round_runner.py": set(),
        "coda/delta_sync/metrics.py": set(),
        "coda/delta_sync/reports.py": set(),
        "coda/delta_sync/config.py": set(),
        "coda/delta_sync/safetensors_header.py": set(),
        "coda/controller/weight_sync_commit.py": {"collect_with_timeout"},
        "coda/backends/megatron/megatron_actor_worker.py": {"update_weights"},
        "coda/backends/sglang/engine.py": {"_flush_cache"},
        "coda/backends/sglang/channel_loader.py": set(),
    }
    for relative, expected in allowed.items():
        tree = ast.parse((root / relative).read_text())
        parents: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node

        def enclosing_function(node):
            current = node
            while current in parents:
                current = parents[current]
                if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    return current.name
            return "<module>"

        found = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            exc_type = node.type
            is_broad = isinstance(exc_type, ast.Name) and exc_type.id == "Exception"
            if is_broad:
                found.add(enclosing_function(node))
        assert found == expected, (relative, found, expected)


def test_mode_c_attaches_optimizer_hooks_and_bitmap_ab_does_not():
    from coda.delta_sync.tracker_attach import initialize_delta_tracker

    class _Range:
        def __init__(self, start, end):
            self.start = start
            self.end = end

    def make_dist_opt():
        shard = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
        inner = torch.optim.SGD([shard], lr=0.1)
        model_param = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
        bucket = SimpleNamespace(grad_data=torch.zeros(4))
        buffer = SimpleNamespace(
            data_parallel_group=SimpleNamespace(size=lambda: 1),
            buckets=[bucket],
        )
        return SimpleNamespace(
            optimizer=inner,
            model_fp32_groups=[[model_param]],
            shard_fp32_groups=[[shard]],
            model_param_gbuf_map={model_param: (0, "fp32", 0)},
            gbuf_ranges=[
                {
                    "fp32": [
                        {
                            "param_map": {
                                model_param: {
                                    "param": _Range(0, 4),
                                    "gbuf_local": _Range(0, 4),
                                }
                            }
                        }
                    ]
                }
            ],
            buffers=[buffer],
        )

    dist_opt_a = make_dist_opt()
    result_a = initialize_delta_tracker(_full_config("A"), dist_opt_a)
    assert result_a.tracker is None
    assert result_a.reason is FullSendReason.DELTA_DISABLED
    assert len(dist_opt_a.optimizer._optimizer_step_pre_hooks) == 0
    assert len(dist_opt_a.optimizer._optimizer_step_post_hooks) == 0

    dist_opt_c = make_dist_opt()
    result_c = initialize_delta_tracker(_full_config("C"), dist_opt_c)
    assert result_c.tracker is not None
    assert len(dist_opt_c.optimizer._optimizer_step_pre_hooks) == 1
    assert len(dist_opt_c.optimizer._optimizer_step_post_hooks) == 1
    assert result_c.tracker.rank_bit_length == 4
    assert result_c.tracker.rank_bitmap.numel() >= 1
