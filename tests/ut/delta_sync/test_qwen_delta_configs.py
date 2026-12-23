"""Parse the Qwen delta-sync configs and check topology/preconditions (T9)."""

from __future__ import annotations

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "conf" / "default.yaml"


def _load(path: Path) -> dict:
    with path.open() as handle:
        return yaml.safe_load(handle)


def _deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _get(cfg: dict, path: str):
    current = cfg
    for part in path.split("."):
        current = current[part]
    return current


def test_default_config_keeps_delta_disabled_in_mode_a():
    default = _load(DEFAULT)
    ds = _get(default, "transfer_mesh.delta_sync")
    assert "enable" not in ds
    assert ds["mode"] == "A"
    assert "timeout" in ds and ds["timeout"] > 0
    assert "audit_freq" not in ds
    assert "dense_fallback_byte_ratio" in ds
    assert ds["periodic_full_interval"] == 10


def test_strict_delta_config_parser_rejects_missing_and_invalid_values():
    import pytest

    from coda.delta_sync.config import WeightSyncSettings, parse_delta_sync_config
    from coda.transfer_mesh.protocol import PROTOCOL_VERSION, TransferMode

    base = {
        "rollout": {"use_fault_tolerance": False},
        "colocate": False,
        "fully_async": {"enable": False},
        "transfer_mesh": {
            "delta_sync": {
                "mode": "C",
                "timeout": 12.5,
                "dense_fallback_byte_ratio": 0.7,
                "index_encoding": True,
                "periodic_full_interval": 10,
            }
        },
    }
    parsed = parse_delta_sync_config(base)
    assert parsed.mode is TransferMode.C
    assert parsed.timeout_seconds == 12.5
    assert parsed.periodic_full_interval == 10
    settings = WeightSyncSettings.from_config(
        base, train_world_size=2, rollout_world_size=4, rollout_engine_count=2
    )
    assert settings.mode is TransferMode.C
    assert settings.delta_capable and settings.delta_enabled
    assert settings.periodic_full_interval == 10
    assert settings.protocol_version == PROTOCOL_VERSION
    settings_a = WeightSyncSettings.from_config(
        {**base, "transfer_mesh": {"delta_sync": {**base["transfer_mesh"]["delta_sync"], "mode": "A"}}},
        train_world_size=2,
        rollout_world_size=4,
        rollout_engine_count=2,
    )
    assert settings_a.mode is TransferMode.A
    assert not settings_a.delta_capable

    bad_mode = {
        **base,
        "transfer_mesh": {
            "delta_sync": {**base["transfer_mesh"]["delta_sync"], "mode": "D"}
        },
    }
    with pytest.raises(ValueError, match="invalid transfer_mesh.delta_sync.mode"):
        parse_delta_sync_config(bad_mode)
    missing = {
        **base,
        "transfer_mesh": {
            "delta_sync": {k: v for k, v in base["transfer_mesh"]["delta_sync"].items() if k != "timeout"}
        },
    }
    with pytest.raises((KeyError, AttributeError)):
        parse_delta_sync_config(missing)
    missing_periodic = {
        **base,
        "transfer_mesh": {
            "delta_sync": {
                k: v
                for k, v in base["transfer_mesh"]["delta_sync"].items()
                if k != "periodic_full_interval"
            }
        },
    }
    with pytest.raises(KeyError, match="periodic_full_interval"):
        parse_delta_sync_config(missing_periodic)
    for invalid in (-1, True, 1.5, "10"):
        bad_periodic = {
            **base,
            "transfer_mesh": {
                "delta_sync": {
                    **base["transfer_mesh"]["delta_sync"],
                    "periodic_full_interval": invalid,
                }
            },
        }
        with pytest.raises(ValueError, match="periodic_full_interval"):
            parse_delta_sync_config(bad_periodic)


CASES = {
    "conf/qwen3_4b/dapo_h20_1node_delta.yaml": {
        "train_gpus": 4,
        "tp": 1,
        "pp": 1,
        "cp": 1,
        "ep": 1,
        "etp": 1,
        "rollout_num_gpus_per_node": 4,
        "replica_gpus": 2,
        "replica_num_nodes": 1,
        "expected_engines": 2,
        "rollout_gpus": 4,
        "dp": 4,
    },
    "conf/qwen3.8_27b/dapo_h20_1node_delta.yaml": {
        "train_gpus": 4,
        "tp": 4,
        "pp": 1,
        "cp": 1,
        "ep": 1,
        "etp": 1,
        "rollout_num_gpus_per_node": 4,
        "replica_gpus": 4,
        "replica_num_nodes": 1,
        "expected_engines": 1,
        "rollout_gpus": 4,
        "dp": 1,
    },
    "conf/qwen3_30b_a3b/dapo_h20_2node_delta.yaml": {
        "train_gpus": 8,
        "tp": 2,
        "pp": 1,
        "cp": 1,
        "ep": 4,
        "etp": 1,
        "rollout_num_gpus_per_node": 8,
        "replica_gpus": 4,
        "replica_num_nodes": 1,
        "expected_engines": 2,
        "rollout_gpus": 8,
        "dp": 4,
    },
}


def test_qwen_delta_configs_match_plan_preconditions_and_topology():
    default_cfg = _load(DEFAULT)
    for relative, expected in CASES.items():
        raw = _load(ROOT / relative)
        cfg = _deep_merge(default_cfg, raw)

        # Delta preconditions from QWEN_E2E_PLAN.md.
        assert cfg["colocate"] is False
        assert _get(cfg, "trainer.qat") is False
        assert _get(cfg, "megatron.ddp_config.use_distributed_optimizer") is True
        assert _get(cfg, "megatron.optimizer.optimizer_cpu_offload") is False
        assert _get(cfg, "megatron.optimizer.chunked_optimizer_state_offload") is True
        assert _get(cfg, "megatron.optimizer.optimizer_state_offload_fraction") == 1.0
        assert _get(cfg, "megatron.optimizer.optimizer_state_offload_chunk_size_mb") == 1024
        ds = _get(cfg, "transfer_mesh.delta_sync")
        assert "enable" not in ds
        assert ds["mode"] == "C"
        assert ds["timeout"] > 0
        assert "audit_freq" not in ds
        assert "enable" not in _get(raw, "transfer_mesh.delta_sync")

        # Topology: training.
        train_gpus = _get(cfg, "trainer.num_gpus_per_node") * _get(cfg, "trainer.num_nodes")
        assert train_gpus == expected["train_gpus"]
        tp = _get(cfg, "megatron.model.tensor_model_parallel_size")
        pp = _get(cfg, "megatron.model.pipeline_model_parallel_size")
        cp = _get(cfg, "megatron.model.context_parallel_size")
        ep = _get(cfg, "megatron.model.expert_model_parallel_size")
        etp = _get(cfg, "megatron.model.expert_tensor_parallel_size")
        assert (tp, pp, cp, ep, etp) == (
            expected["tp"],
            expected["pp"],
            expected["cp"],
            expected["ep"],
            expected["etp"],
        )
        assert train_gpus // (tp * pp * cp) == expected["dp"]

        # Topology: rollout replicas.
        rollout_ngn = _get(cfg, "rollout.num_gpus_per_node")
        replica = _get(cfg, "rollout.sglang_replicas.regular")
        assert rollout_ngn == expected["rollout_num_gpus_per_node"]
        assert replica["num_gpus_per_replica"] == expected["replica_gpus"]
        assert replica["num_nodes"] == expected["replica_num_nodes"]
        gpus_per_engine = min(replica["num_gpus_per_replica"], rollout_ngn)
        engines = (
            replica["num_nodes"] * rollout_ngn // gpus_per_engine
        )
        assert engines == expected["expected_engines"]
        assert engines * gpus_per_engine == expected["rollout_gpus"]

        # Values that must be explicit in the delta file itself (not inherited).
        assert "colocate" in raw and raw["colocate"] is False
        assert _get(raw, "trainer.num_gpus_per_node") == expected["train_gpus"]
        assert _get(raw, "trainer.num_nodes") == 1
        assert _get(raw, "rollout.num_gpus_per_node") == expected["rollout_num_gpus_per_node"]
        assert _get(raw, "rollout.sglang_replicas.regular.num_gpus_per_replica") == expected[
            "replica_gpus"
        ]
        assert _get(raw, "rollout.sglang_replicas.regular.num_nodes") == expected[
            "replica_num_nodes"
        ]
        assert _get(raw, "megatron.model.tensor_model_parallel_size") == expected["tp"]
        assert _get(raw, "megatron.model.pipeline_model_parallel_size") == expected["pp"]


def test_q3_explicitly_sets_expert_tensor_parallel_size_one():
    raw = _load(ROOT / "conf/qwen3_30b_a3b/dapo_h20_2node_delta.yaml")
    assert _get(raw, "megatron.model.expert_tensor_parallel_size") == 1
    assert _get(raw, "megatron.model.expert_model_parallel_size") == 4


def test_delta_sync_topology_gates_reject_colocate_bc_and_fully_async_c():
    import pytest

    from coda.delta_sync.config import parse_delta_sync_config

    def make(mode, *, colocate, fully_async):
        return {
            "rollout": {"use_fault_tolerance": False},
            "colocate": colocate,
            "fully_async": {"enable": fully_async},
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

    assert parse_delta_sync_config(make("A", colocate=True, fully_async=True)).mode.value == "A"
    with pytest.raises(ValueError, match="colocate=false"):
        parse_delta_sync_config(make("C", colocate=True, fully_async=False))
    with pytest.raises(ValueError, match="fully_async"):
        parse_delta_sync_config(make("C", colocate=False, fully_async=True))
    assert parse_delta_sync_config(make("C", colocate=False, fully_async=False)).mode.value == "C"
    with pytest.raises(ValueError, match="expected A or C"):
        parse_delta_sync_config(make("B", colocate=False, fully_async=False))
