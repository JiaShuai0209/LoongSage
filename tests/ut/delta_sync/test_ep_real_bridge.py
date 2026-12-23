"""Real Megatron-Bridge mapping classes with CPU gloo EP/DP tests (<=8 procs)."""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace

import pytest
import torch

try:
    from megatron.bridge.models.conversion.param_mapping import (
        AutoMapping,
        GatedMLPMapping,
    )
    from megatron.bridge.models.conversion.model_bridge import WeightConversionTask
except Exception as exc:  # pragma: no cover - Bridge is only installed on the pod
    pytest.skip(f"Megatron-Bridge not importable: {exc}", allow_module_level=True)

import torch.distributed as dist
import torch.multiprocessing as mp

from coda.delta_sync.contribution import ParallelCoords
from coda.delta_sync.table_adapter import (
    ModelGeometry,
    build_local_task_contributions,
    combine_rank_contributions,
    describe_task_outputs,
)
from coda.delta_sync.tracker_attach import LocalBitBinding


class _FakeExpertModule(torch.nn.Module):
    def __init__(self, num_experts: int):
        super().__init__()
        self.config = SimpleNamespace(num_moe_experts=num_experts)


class TERowParallelLinear(_FakeExpertModule):
    pass


class TEColumnParallelLinear(_FakeExpertModule):
    pass


def _make_groups(rank: int, world: int, ep_size: int, dp_size: int):
    singletons = [dist.new_group([r]) for r in range(world)]
    own_single = singletons[rank]
    if dp_size == 1:
        ep_group = dist.group.WORLD
    else:
        ep_groups = [
            dist.new_group([d * ep_size + i for i in range(ep_size)])
            for d in range(dp_size)
        ]
        ep_group = ep_groups[rank // ep_size]
    return SimpleNamespace(
        pp=own_single, ep=ep_group, tp=own_single, expt_tp=own_single
    )


def _assemble_from_rank_bools(table, tensor_id, rank_bools):
    spec = table.tensor(tensor_id)
    out = torch.zeros(spec.numel, dtype=torch.bool)
    for rank, local_offset, hf_offset, length in table.iter_contiguous_blocks(tensor_id):
        out[hf_offset : hf_offset + length] = rank_bools[rank][
            local_offset : local_offset + length
        ]
    return out


def _worker(rank, world, ep_size, dp_size, kind, init_file):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world,
    )
    try:
        num_experts = 8
        local_id = 0
        if kind == "gated":
            intermediate, hidden = 4, 3
            local_shape = (2 * intermediate, hidden)
            megatron_param = f"decoder.layers.0.mlp.experts.linear_fc1.weight{local_id}"
            gate = f"layers.0.ffn.experts.{local_id}.w1.weight"
            up = f"layers.0.ffn.experts.{local_id}.w3.weight"
            mapping = GatedMLPMapping(megatron_param, gate, up)
            module = _FakeExpertModule(num_experts)
            hf_names = [f"layers.0.ffn.experts.{i}.w1.weight" for i in range(0, 8, 2)] + [
                f"layers.0.ffn.experts.{i}.w3.weight" for i in range(0, 8, 2)
            ]
        elif kind == "row":
            hidden, intermediate = 3, 4
            local_shape = (hidden, intermediate)
            megatron_param = f"decoder.layers.0.mlp.experts.linear_fc2.weight{local_id}"
            hf_name = f"layers.0.ffn.experts.{local_id}.w2.weight"
            mapping = AutoMapping(megatron_param, hf_name)
            module = TERowParallelLinear(num_experts)
            hf_names = [f"layers.0.ffn.experts.{i}.w2.weight" for i in range(0, 8, 2)]
        else:
            intermediate, hidden = 4, 3
            local_shape = (intermediate, hidden)
            megatron_param = f"decoder.layers.0.mlp.experts.linear_fc1.weight{local_id}"
            hf_name = f"layers.0.ffn.experts.{local_id}.w1.weight"
            mapping = AutoMapping(megatron_param, hf_name)
            module = TEColumnParallelLinear(num_experts)
            hf_names = [f"layers.0.ffn.experts.{i}.w1.weight" for i in range(0, 8, 2)]

        mapping.set_process_groups_from_pg_collection(
            _make_groups(rank, world, ep_size, dp_size)
        )
        local = torch.arange(
            rank * 1000, rank * 1000 + local_shape[0] * local_shape[1], dtype=torch.float32
        ).reshape(local_shape)
        task = WeightConversionTask(
            param_name=megatron_param,
            global_param_name=megatron_param,
            mapping=mapping,
            pp_rank=0,
            megatron_module=module,
            param_weight=local,
        )
        # Real Bridge export must produce the same HF names, order and shapes.
        exported = mapping.megatron_to_hf(local, module)
        assert list(exported.keys()) == hf_names
        assert all(tuple(t.shape) == tuple(d.shape) for t, d in zip(exported.values(), describe_task_outputs(task, ModelGeometry(num_experts=num_experts), 0)))
        geometry = ModelGeometry(num_experts=num_experts)
        descs = describe_task_outputs(task, geometry, 0)
        assert [d.hf_name for d in descs] == hf_names
        assert all(d.full_send_reason is None for d in descs)

        ep_rank = rank % ep_size
        dp_rank = rank // ep_size
        numel = local.numel()
        if dp_size == 1:
            start, end = 0, numel
        else:
            assert numel % dp_size == 0
            shard = numel // dp_size
            start, end = dp_rank * shard, (dp_rank + 1) * shard
        coords = ParallelCoords(
            ep_rank=ep_rank,
            ep_size=ep_size,
            dp_cp_rank=dp_rank,
            dp_cp_size=dp_size,
        )
        binding = LocalBitBinding(param_range=(start, end), local_bit_start=0)
        contribution = build_local_task_contributions(
            [task],
            geometry,
            rank=rank,
            coords=coords,
            bindings_by_task={0: binding},
        )
        payload = (
            rank,
            contribution,
            end - start,
            ((0, end - start),),
            (local.reshape(-1)[start:end] % 2 == 0).bool(),
        )
        gathered = [None] * world
        dist.all_gather_object(gathered, payload)
        by_rank = {}
        bit_lengths = {}
        valid_ranges = {}
        rank_bools = {}
        for r, contrib, bit_len, lvr, local_bool in gathered:
            by_rank[r] = contrib
            bit_lengths[r] = bit_len
            valid_ranges[r] = lvr
            rank_bools[r] = local_bool
        result = combine_rank_contributions(
            by_rank,
            local_bit_lengths=bit_lengths,
            local_valid_ranges=valid_ranges,
        )
        table = result.table
        assert [spec.hf_name for spec in table.tensors] == hf_names
        for tid, (name, exported_tensor) in enumerate(exported.items()):
            assembled = _assemble_from_rank_bools(table, tid, rank_bools)
            expected = (exported_tensor.reshape(-1) % 2 == 0).bool()
            assert torch.equal(assembled, expected), f"{name}: region bits mismatch"
    finally:
        dist.destroy_process_group()


def _run(world, ep_size, dp_size, kind):
    fd, init_file = tempfile.mkstemp(prefix="ep_gloo_")
    os.close(fd)
    os.unlink(init_file)
    try:
        mp.spawn(
            _worker,
            args=(world, ep_size, dp_size, kind, init_file),
            nprocs=world,
            join=True,
        )
    finally:
        if os.path.exists(init_file):
            os.unlink(init_file)


def test_real_bridge_gated_mlp_ep4_dp2():
    _run(world=8, ep_size=4, dp_size=2, kind="gated")


def test_real_bridge_auto_row_ep4():
    _run(world=4, ep_size=4, dp_size=1, kind="row")


def test_real_bridge_auto_column_ep4():
    _run(world=4, ep_size=4, dp_size=1, kind="column")
