"""EP per-expert mapping, preflight, and receiver preflight tests."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch

from coda.delta_sync.contribution import ParallelCoords
from coda.delta_sync.table_adapter import (
    ModelGeometry,
    build_local_task_contributions,
    build_table_or_fallback,
    combine_rank_contributions,
    describe_task_outputs,
    preflight_static_task_reasons,
)
from coda.delta_sync.tracker_attach import LocalBitBinding
from coda.delta_sync.types import FullSendReason


def _mapping(cls_name: str, **attrs):
    cls = type(cls_name, (), {})
    obj = cls()
    for key, value in attrs.items():
        setattr(obj, key, value)
    return obj


def _task(mapping, local_shape, global_param_name="p.weight", *, dtype=torch.float32, **extra):
    param = torch.zeros(local_shape, dtype=dtype) if local_shape is not None else None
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
        megatron_module=None,
    )
    for key, value in extra.items():
        setattr(task, key, value)
    return task


class _Header:
    def __init__(self, entries):
        self.entries = entries

    def lookup(self, name):
        return self.entries.get(name)


def _assemble(table, tensor_id, rank_bools):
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


def test_parse_expert_number_matches_bridge_three_patterns():
    from coda.delta_sync.table_adapter import _parse_expert_number

    assert _parse_expert_number("decoder.layers.0.mlp.experts.local_experts.7.linear_fc1.weight") == 7
    assert _parse_expert_number("decoder.layers.0.mlp.experts.linear_fc1.weight17") == 17
    assert _parse_expert_number("decoder.layers.0.mlp.experts.3.linear_fc2.weight") == 3
    assert _parse_expert_number("decoder.layers.0.mlp.experts.linear_fc1.bias4") == 4
    assert _parse_expert_number("decoder.layers.0.mlp.router.weight") is None


def _gated_ep_task(ep_size=4, etp_size=1, local_shape=(8, 3), local_id=1, num_experts=8):
    mapping = _mapping(
        "GatedMLPMapping",
        hf_param={
            "gate": f"layers.0.ffn.experts.{local_id}.w1.weight",
            "up": f"layers.0.ffn.experts.{local_id}.w3.weight",
        },
        megatron_param=f"decoder.layers.0.mlp.experts.linear_fc1.weight{local_id}",
        is_expert=True,
        ep_size=ep_size,
        ep_rank=0,
        etp_size=etp_size,
        etp_rank=0,
        tp_size=etp_size,
        tp_rank=0,
    )
    return _task(
        mapping,
        local_shape,
        f"decoder.layers.0.mlp.experts.linear_fc1.weight{local_id}",
        num_experts=num_experts,
    )


def test_gated_mlp_expert_ep_outputs_names_order_shapes():
    geometry = ModelGeometry(num_experts=8)
    task = _gated_ep_task()
    descs = describe_task_outputs(task, geometry, 0)
    assert [d.hf_name for d in descs] == [
        "layers.0.ffn.experts.1.w1.weight",
        "layers.0.ffn.experts.3.w1.weight",
        "layers.0.ffn.experts.5.w1.weight",
        "layers.0.ffn.experts.7.w1.weight",
        "layers.0.ffn.experts.1.w3.weight",
        "layers.0.ffn.experts.3.w3.weight",
        "layers.0.ffn.experts.5.w3.weight",
        "layers.0.ffn.experts.7.w3.weight",
    ]
    assert [d.shape for d in descs] == [(4, 3)] * 8
    assert [d.output_index for d in descs] == list(range(8))


def test_gated_mlp_expert_ep_regions_cover_and_match_local_bits():
    geometry = ModelGeometry(num_experts=8)
    ep = 4
    local_shape = (8, 3)
    rank_tasks, coords, bindings, bools = {}, {}, {}, {}
    for r in range(ep):
        task = _gated_ep_task(ep_size=ep, local_shape=local_shape, local_id=1, num_experts=8)
        local = torch.arange(r * 100, r * 100 + 24, dtype=torch.float32).reshape(local_shape)
        task.param_weight = local
        rank_tasks[r] = [task]
        coords[r] = ParallelCoords(ep_rank=r, ep_size=ep)
        bindings[r] = {0: LocalBitBinding(param_range=(0, local.numel()), local_bit_start=0)}
        bools[r] = {0: (local.reshape(-1) % 2 == 0).bool()}
    contributions = {
        r: build_local_task_contributions(
            rank_tasks[r], geometry, rank=r, coords=coords[r], bindings_by_task=bindings[r]
        )
        for r in range(ep)
    }
    lvr = {r: ((0, local_shape[0] * local_shape[1]),) for r in range(ep)}
    bit_lengths = {r: local_shape[0] * local_shape[1] for r in range(ep)}
    result = combine_rank_contributions(contributions, local_bit_lengths=bit_lengths, local_valid_ranges=lvr)
    assert result.table.tensor_count == 8
    for tid in range(8):
        spec = result.table.tensor(tid)
        assert len(spec.hf_name.split("experts.")[1].split(".")[0]) >= 1
        owner = (tid % ep)
        regions = result.table.regions_for(tid)
        assert {reg.rank for reg in regions} == {owner}
        expected = bools[owner][0].reshape(local_shape)
        if tid < ep:
            expected = expected[:4].reshape(-1)
        else:
            expected = expected[4:].reshape(-1)
        assert torch.equal(_assemble(result.table, tid, {owner: bools[owner][0]}), expected)


@pytest.mark.parametrize("kind", ["row", "column"])
def test_auto_mapping_expert_ep_outputs_and_regions(kind):
    geometry = ModelGeometry(num_experts=8)
    ep = 4
    local_shape = (3, 4) if kind == "row" else (4, 3)
    hf_name = "layers.0.ffn.experts.1.w2.weight" if kind == "row" else "layers.0.ffn.experts.1.w1.weight"
    mapping = _mapping(
        "AutoMapping",
        hf_param=hf_name,
        megatron_param="decoder.layers.0.mlp.experts.linear_fc2.weight1" if kind == "row" else "decoder.layers.0.mlp.experts.linear_fc1.weight1",
        is_expert=True,
        ep_size=ep,
        ep_rank=0,
        etp_size=1,
        etp_rank=0,
        tp_size=1,
        tp_rank=0,
        _mapping=_mapping(
            "RowParallelMapping" if kind == "row" else "ColumnParallelMapping",
            hf_param=hf_name,
            is_expert=True,
            ep_size=ep,
            ep_rank=0,
            etp_size=1,
            etp_rank=0,
            tp_size=1,
            tp_rank=0,
        ),
    )
    task = _task(
        mapping,
        local_shape,
        "decoder.layers.0.mlp.experts.linear_fc2.weight1" if kind == "row" else "decoder.layers.0.mlp.experts.linear_fc1.weight1",
        num_experts=8,
    )
    descs = describe_task_outputs(task, geometry, 0)
    assert [d.hf_name for d in descs] == [
        f"layers.0.ffn.experts.{i}.w2.weight" if kind == "row" else f"layers.0.ffn.experts.{i}.w1.weight"
        for i in (1, 3, 5, 7)
    ]
    assert [d.shape for d in descs] == [local_shape] * 4
    # Build across EP ranks.
    rank_tasks, coords, bindings, bools = {}, {}, {}, {}
    for r in range(ep):
        t = _task(
            mapping,
            local_shape,
            "decoder.layers.0.mlp.experts.linear_fc2.weight1" if kind == "row" else "decoder.layers.0.mlp.experts.linear_fc1.weight1",
            num_experts=8,
        )
        local = torch.arange(r * 50, r * 50 + local_shape[0] * local_shape[1], dtype=torch.float32).reshape(local_shape)
        t.param_weight = local
        rank_tasks[r] = [t]
        coords[r] = ParallelCoords(ep_rank=r, ep_size=ep)
        bindings[r] = {0: LocalBitBinding(param_range=(0, local.numel()), local_bit_start=0)}
        bools[r] = {0: (local.reshape(-1) % 2 == 1).bool()}
    contributions = {
        r: build_local_task_contributions(
            rank_tasks[r], geometry, rank=r, coords=coords[r], bindings_by_task=bindings[r]
        )
        for r in range(ep)
    }
    lvr = {r: ((0, local_shape[0] * local_shape[1]),) for r in range(ep)}
    bit_lengths = {r: local_shape[0] * local_shape[1] for r in range(ep)}
    result = combine_rank_contributions(contributions, local_bit_lengths=bit_lengths, local_valid_ranges=lvr)
    assert result.table.tensor_count == 4
    for tid in range(4):
        owner = tid
        assert {reg.rank for reg in result.table.regions_for(tid)} == {owner}
        assert torch.equal(
            _assemble(result.table, tid, {owner: bools[owner][0]}),
            bools[owner][0],
        )


def test_etp_gt_1_falls_back_static_full():
    geometry = ModelGeometry(num_experts=8)
    task = _gated_ep_task(etp_size=2)
    header = _Header(
        {
            "layers.0.ffn.experts.1.w1.weight": ((4, 3), torch.bfloat16),
            "layers.0.ffn.experts.1.w3.weight": ((4, 3), torch.bfloat16),
        }
    )
    descs = describe_task_outputs(task, geometry, 0, checkpoint_header=header)
    assert descs and all(d.full_send_reason is FullSendReason.EP_ORDER_UNKNOWN for d in descs)


def test_preflight_marks_only_buffer_static_full_and_logs_summary(caplog):
    geometry = ModelGeometry(num_experts=8)
    buffer = torch.zeros(4, dtype=torch.float32)
    buf_mapping = _mapping(
        "ReplicatedMapping",
        hf_param="layers.0.ffn.gate.bias",
        megatron_param="decoder.layers.0.mlp.router.expert_bias",
        is_expert=False,
        tp_size=1,
        tp_rank=0,
    )
    buf_task = _task(buf_mapping, (4,), "decoder.layers.0.mlp.router.expert_bias")
    buf_task.param_weight = buffer
    unbound_mapping = _mapping(
        "ColumnParallelMapping",
        hf_param="layers.0.ffn.extra.weight",
        megatron_param="decoder.layers.0.mlp.extra.weight",
        is_expert=False,
        tp_size=1,
        tp_rank=0,
    )
    unbound_task = _task(unbound_mapping, (2, 2), "decoder.layers.0.mlp.extra.weight")
    with caplog.at_level(logging.INFO):
        reasons = preflight_static_task_reasons(
            [buf_task, unbound_task],
            {},
            buffer_param_ids=[id(buffer)],
            geometry=geometry,
            rank=0,
        )
    # Only buffers are classified per rank; missing binding is global.
    assert reasons == {0: (FullSendReason.PERSISTENT_BUFFER, "buffer")}
    text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "layers.0.ffn.gate.bias" in text and "PERSISTENT_BUFFER" in text
    assert "[delta preflight] summary rank=0 static_full_tasks=1 " in text
    assert "static_full_outputs=1 static_full_bytes=16 reasons={'PERSISTENT_BUFFER': 1}" in text
    # Table build: buffer stays PERSISTENT_BUFFER; unbound-with-no-rank-coverage
    # degrades globally via combine zero-region fallback.
    with caplog.at_level(logging.WARNING):
        result, error = build_table_or_fallback(
            [buf_task, unbound_task],
            geometry,
            rank=0,
            world_size=1,
            group=None,
            bindings_by_task={},
            coords=ParallelCoords(),
            local_bit_length=0,
            local_valid_ranges=(),
            static_task_reasons=reasons,
        )
    assert error is None and result is not None
    specs = {spec.hf_name: spec for spec in result.table.tensors}
    assert specs["layers.0.ffn.gate.bias"].full_send_reason is FullSendReason.PERSISTENT_BUFFER
    assert specs["layers.0.ffn.extra.weight"].full_send_reason is FullSendReason.TRACKER_UNAVAILABLE


def test_dp2_small_param_bound_on_one_rank_builds_and_roundtrips():
    geometry = ModelGeometry()
    shape = (2, 2)
    mapping = _mapping(
        "ColumnParallelMapping",
        hf_param="layers.0.norm.weight",
        megatron_param="decoder.layers.0.norm.weight",
        is_expert=False,
        tp_size=1,
        tp_rank=0,
    )
    tasks = {}
    coords = {}
    bindings = {}
    bools = {}
    for rank in range(2):
        task = _task(mapping, shape, "decoder.layers.0.norm.weight")
        tasks[rank] = [task]
        coords[rank] = ParallelCoords(dp_cp_rank=rank, dp_cp_size=2)
        if rank == 0:
            # Small parameter lives only on DP rank 0; DP rank 1 has no binding.
            bindings[rank] = {0: LocalBitBinding(param_range=(0, 4), local_bit_start=0)}
            bools[rank] = {0: torch.tensor([True, False, True, False])}
        else:
            bindings[rank] = {}
            bools[rank] = {}
    contributions = {
        r: build_local_task_contributions(
            tasks[r], geometry, rank=r, coords=coords[r], bindings_by_task=bindings[r]
        )
        for r in range(2)
    }
    result = combine_rank_contributions(
        contributions,
        local_bit_lengths={0: 4, 1: 0},
        local_valid_ranges={0: ((0, 4),), 1: ()},
    )
    spec = result.table.tensor(0)
    assert spec.full_send_reason is None
    assert {reg.rank for reg in result.table.regions_for(0)} == {0}
    assert torch.equal(
        _assemble(result.table, 0, {0: bools[0][0]}),
        torch.tensor([True, False, True, False]),
    )


def test_frozen_param_no_binding_any_rank_degrades_globally(caplog):
    geometry = ModelGeometry()
    mapping = _mapping(
        "ReplicatedMapping",
        hf_param="layers.0.frozen.weight",
        megatron_param="decoder.layers.0.frozen.weight",
        is_expert=False,
        tp_size=1,
        tp_rank=0,
    )
    task = _task(mapping, (2, 2), "decoder.layers.0.frozen.weight")
    with caplog.at_level(logging.WARNING):
        result, error = build_table_or_fallback(
            [task],
            geometry,
            rank=0,
            world_size=1,
            group=None,
            bindings_by_task={},
            coords=ParallelCoords(),
            local_bit_length=0,
            local_valid_ranges=(),
        )
    assert error is None and result is not None
    spec = result.table.tensor(0)
    assert spec.full_send_reason is FullSendReason.TRACKER_UNAVAILABLE
    text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "layers.0.frozen.weight" in text and "TRACKER_UNAVAILABLE" in text


def test_builder_demote_uncovered_to_full_returns_names():
    from coda.delta_sync.contribution import ContributionTableBuilder

    builder = ContributionTableBuilder()
    builder.add_tensor("covered", (1,), torch.float32)
    builder.add_tensor("empty", (1,), torch.float32)
    from coda.delta_sync.contribution import direct_regions

    builder.add_regions(0, direct_regions(0, 0, (1,)))
    demoted = builder.demote_uncovered_to_full(FullSendReason.TRACKER_UNAVAILABLE)
    assert demoted == ("empty",)
    assert builder._specs[1].full_send_reason is FullSendReason.TRACKER_UNAVAILABLE
    assert builder._specs[0].full_send_reason is None


def test_zero_region_output_falls_back_static_full_and_logs(caplog):
    geometry = ModelGeometry(num_experts=8)
    task = _gated_ep_task(ep_size=4)
    # coords says EP size 1, so no rank owns the EP outputs -> zero regions.
    with caplog.at_level(logging.WARNING):
        result, error = build_table_or_fallback(
            [task],
            geometry,
            rank=0,
            world_size=1,
            group=None,
            bindings_by_task={0: LocalBitBinding(param_range=(0, 24), local_bit_start=0)},
            coords=ParallelCoords(ep_rank=0, ep_size=1),
            local_bit_length=24,
            local_valid_ranges=((0, 24),),
        )
    assert error is None and result is not None
    for spec in result.table.tensors:
        assert spec.full_send_reason is FullSendReason.EP_ORDER_UNKNOWN
        assert result.table.regions_for(spec.tensor_id) == ()
    text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "layers.0.ffn.experts.1.w1.weight" in text
    assert "EP_ORDER_UNKNOWN" in text


def test_receiver_preflight_env_backend_and_derived_cache(monkeypatch):
    from coda.backends.sglang import direct_write as dw

    safe_env = {
        "SGLANG_DSV4_FP4_EXPERTS": "0",
        "SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED": "0",
        "SGLANG_OPT_FUSE_WQA_WKV": "0",
        "SGLANG_OPT_FP8_WO_A_GEMM": "0",
        "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "0",
        "SGLANG_OPT_USE_TILELANG_MHC_PRE": "0",
    }
    for key, value in safe_env.items():
        monkeypatch.setenv(key, value)

    class UnquantizedFusedMoEMethod:
        pass

    class _MoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w13_weight = torch.nn.Parameter(torch.zeros(2, 4, 3), requires_grad=False)
            self.w2_weight = torch.nn.Parameter(torch.zeros(2, 3, 2), requires_grad=False)
            self.quant_method = UnquantizedFusedMoEMethod()
            self.quant_config = None
            self.runner_backend = "triton"
            self.moe_runner_config = SimpleNamespace(gate_up_interleaved=True)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="deepseek_v41", architectures=())
            self.moe = _MoE()

    model = _Model()
    assert dw.preflight_receiver(model) == ()
    # Env/backend checks are cached; clear the cache when mutating them in tests.
    monkeypatch.setenv("SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED", "1")
    delattr(model, "_coda_env_backend_preflight_errors")
    errors = dw.preflight_receiver(model)
    assert any("SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED" in e for e in errors)
    monkeypatch.setenv("SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED", "0")
    delattr(model, "_coda_env_backend_preflight_errors")
    model.moe.quant_method.use_flashinfer_cutlass = True
    errors = dw.preflight_receiver(model)
    assert any("use_flashinfer_cutlass" in e for e in errors)
    model.moe.quant_method.use_flashinfer_cutlass = False
    delattr(model, "_coda_env_backend_preflight_errors")
    model.moe.runner_backend = "auto"
    errors = dw.preflight_receiver(model)
    assert any("runner_backend" in e for e in errors)
    model.moe.runner_backend = "triton"
    delattr(model, "_coda_env_backend_preflight_errors")
    model.moe._derived_weight_cache_error = "stale cache"
    errors = dw.preflight_receiver(model)
    assert any("stale cache" in e for e in errors)


def test_receiver_preflight_cpu_payload_rejected(monkeypatch):
    from coda.backends.sglang import direct_write as dw
    from coda.transfer_mesh.protocol import ManifestEntry, manifest_digest

    class _M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))

        def load_weights(self, weights):
            for name, tensor in weights:
                self.p.data.copy_(tensor)

    model = _M()
    manifest = [ManifestEntry(tensor_id=0, hf_name="p", shape=(4,), dtype="torch.float32")]
    with pytest.raises(dw.RecordingError, match="preflight CPU payload"):
        dw.record_full_load(
            model,
            [("p", torch.zeros(4, dtype=torch.float32))],
            manifest=manifest,
            table_epoch=1,
            expected_device="cuda",
        )


def test_receiver_preflight_forces_all_non_direct_on_error(monkeypatch):
    from coda.backends.sglang import direct_write as dw
    from coda.transfer_mesh.protocol import ManifestEntry

    class _M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="deepseek_v41", architectures=())
            self.p = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))

        def load_weights(self, weights):
            for name, tensor in weights:
                self.p.data.copy_(tensor)

    monkeypatch.setenv("SGLANG_DSV4_FP4_EXPERTS", "1")
    model = _M()
    manifest = [ManifestEntry(tensor_id=0, hf_name="p", shape=(4,), dtype="torch.float32")]
    recording = dw.record_full_load(
        model,
        [("p", torch.zeros(4, dtype=torch.float32))],
        manifest=manifest,
        table_epoch=1,
        expected_device="cpu",
    )
    rules = recording.receiver_rules()
    assert list(rules.non_direct_tensor_ids) == [0]
    assert recording.targets_by_param == {}

def test_delta_coords_reads_ep_rank_and_world_size():
    from coda.delta_sync.tracker_attach import delta_coords

    class _PS:
        def get_data_parallel_group(self, with_context_parallel=False):
            return None

        def get_tensor_model_parallel_rank(self):
            return 1

        def get_pipeline_model_parallel_rank(self):
            return 2

        def get_expert_model_parallel_rank(self):
            return 3

        def get_expert_model_parallel_world_size(self):
            return 8

        def get_expert_tensor_parallel_world_size(self):
            return 2

    class _Dist:
        @staticmethod
        def get_rank(group=None):
            return 0

        @staticmethod
        def get_world_size(group=None):
            return 2

    coords = delta_coords(_PS(), _Dist())
    assert coords == ParallelCoords(
        tp_rank=1,
        pp_rank=2,
        dp_cp_rank=0,
        dp_cp_size=2,
        ep_rank=3,
        ep_size=8,
        etp_size=2,
    )

def test_model_geometry_reads_n_routed_experts():
    cfg = SimpleNamespace(
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=16,
        head_dim=8,
        vocab_size=100,
        n_routed_experts=16,
        dtype=torch.bfloat16,
    )
    geometry = ModelGeometry.from_config(cfg)
    assert geometry.num_experts == 16

def test_hc_alpha_secondary_mapping_emits_no_output():
    geometry = ModelGeometry(num_experts=16)
    mapping = _mapping(
        "_HCAlphaSecondaryMapping",
        hf_param="layers.0.hc_ffn_scale",
        megatron_param="decoder.layers.0.mlp_hyper_connection.alpha_post",
    )
    task = _task(mapping, (1,), "decoder.layers.0.mlp_hyper_connection.alpha_post")
    assert describe_task_outputs(task, geometry, 0) == ()

def test_bridge_optional_mapping_subclasses_are_recognized():
    geometry = ModelGeometry(num_experts=16)
    rep = _mapping(
        "_ReplicatedOptional",
        hf_param="layers.2.attn.compressor.norm.weight",
        megatron_param="decoder.layers.2.self_attention.core_attention.compressor.norm.weight",
        tp_rank=0,
        tp_size=1,
    )
    task = _task(rep, (512,), "decoder.layers.2.self_attention.core_attention.compressor.norm.weight", dtype=torch.float32)
    descs = describe_task_outputs(task, geometry, 0)
    assert len(descs) == 1 and descs[0].full_send_reason is None
    assert descs[0].dtype is torch.float32
    auto = _mapping(
        "_AutoOptional",
        hf_param="layers.0.ffn.gate.bias",
        megatron_param="decoder.layers.0.mlp.router.expert_bias",
        pp_size=1,
        _mapping=_mapping(
            "ReplicatedMapping",
            hf_param="layers.0.ffn.gate.bias",
            megatron_param="decoder.layers.0.mlp.router.expert_bias",
            tp_rank=0,
            tp_size=1,
        ),
    )
    task2 = _task(auto, (4,), "decoder.layers.0.mlp.router.expert_bias", dtype=torch.float32)
    descs2 = describe_task_outputs(task2, geometry, 0, checkpoint_header=_Header({"layers.0.ffn.gate.bias": ((4,), torch.float32)}))
    assert len(descs2) == 1 and descs2[0].full_send_reason is None

def test_no_output_task_guards_shared_hf_output_to_static_full(caplog):
    geometry = ModelGeometry(num_experts=16)
    primary_mapping = _mapping(
        "ReplicatedMapping",
        hf_param="layers.0.hc_ffn_scale",
        megatron_param="decoder.layers.0.mlp_hyper_connection.alpha_pre",
        tp_rank=0,
        tp_size=1,
    )
    primary_task = _task(primary_mapping, (3,), "decoder.layers.0.mlp_hyper_connection.alpha_pre", dtype=torch.float32)
    secondary_mapping = _mapping(
        "_HCAlphaSecondaryMapping",
        hf_param="layers.0.hc_ffn_scale",
        megatron_param="decoder.layers.0.mlp_hyper_connection.alpha_post",
    )
    secondary_task = _task(secondary_mapping, (1,), "decoder.layers.0.mlp_hyper_connection.alpha_post", dtype=torch.float32)
    with caplog.at_level(logging.WARNING):
        result, error = build_table_or_fallback(
            [primary_task, secondary_task],
            geometry,
            rank=0,
            world_size=1,
            group=None,
            bindings_by_task={0: LocalBitBinding(param_range=(0, 3), local_bit_start=0)},
            coords=ParallelCoords(),
            local_bit_length=3,
            local_valid_ranges=((0, 3),),
        )
    assert error is None and result is not None
    assert result.table.tensor_count == 1
    spec = result.table.tensor(0)
    assert spec.hf_name == "layers.0.hc_ffn_scale"
    assert spec.full_send_reason is FullSendReason.UNSUPPORTED_MAPPING
    text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "layers.0.hc_ffn_scale" in text and "no_output task shares hf_param" in text

