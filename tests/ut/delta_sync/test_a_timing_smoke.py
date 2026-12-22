"""Smoke checks for A-timing instrumentation imports and syntax."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
ACTOR = ROOT / "coda/backends/megatron/megatron_actor_worker.py"
ENGINE = ROOT / "coda/backends/sglang/engine.py"
TRAINER = ROOT / "coda/controller/trainer.py"


def _imported_top_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_timing_modules_import_time_and_compile():
    for path in (ACTOR, ENGINE, TRAINER):
        compile(path.read_text(), str(path), "exec")
        assert "time" in _imported_top_names(path), path


def test_actor_module_imports_when_dependencies_available():
    try:
        module = importlib.import_module(
            "coda.backends.megatron.megatron_actor_worker"
        )
    except ImportError as exc:
        pytest.skip(f"megatron actor dependencies unavailable: {exc}")
    assert callable(module.MegatronActorWorker.update_weights)
    assert callable(module.MegatronActorWorker._log_ws_timing)
