"""AST structure checks (MC-O-07): no silent method deletion or broken self calls."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CHECKED_CLASSES = {
    "Trainer": "coda/controller/trainer.py",
    "MegatronActorWorker": "coda/backends/megatron/megatron_actor_worker.py",
    "RolloutManager": "coda/controller/rollout_manager.py",
    "ReplicaGroup": "coda/backends/replica_group.py",
}

# Removed methods from the 48c0fee baseline, each with a reason.
ALLOWED_REMOVED = {
    ("Trainer", "_init_channel_meta"): (
        "replaced by plan-driven _build_channel_meta_for_plan + build_weight_sync_channel_meta"
    ),
    ("Trainer", "_update_weights"): (
        "replaced by _sync_weights_to_version with commit barrier, reports and recovery"
    ),
}


def _class_methods(source: str, class_name: str) -> set[str]:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                item.name
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
    raise AssertionError(f"class {class_name} not found")


def test_trainer_self_and_trainer_calls_resolve_to_defined_methods():
    source = (ROOT / "coda/controller/trainer.py").read_text()
    tree = ast.parse(source)
    methods = _class_methods(source, "Trainer")
    # Callable instance attributes assigned on self are valid call targets too.
    assigned_attrs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
            if isinstance(node.ctx, ast.Store):
                assigned_attrs.add(node.attr)
    missing = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute):
            continue
        if not isinstance(func.value, ast.Name):
            continue
        if func.value.id == "self":
            if func.attr not in methods and func.attr not in assigned_attrs:
                missing.append((func.attr, node.lineno))
        elif func.value.id == "trainer":
            if func.attr not in methods:
                missing.append((func.attr, node.lineno))
    assert not missing, f"undefined self/trainer calls in trainer.py: {missing}"


def test_public_methods_and_loops_not_deleted_since_m_b_baseline():
    for class_name, relative in CHECKED_CLASSES.items():
        baseline = subprocess.check_output(
            ["git", "-C", str(ROOT), "show", f"48c0fee:{relative}"],
            text=True,
        )
        old = _class_methods(baseline, class_name)
        new = _class_methods((ROOT / relative).read_text(), class_name)
        removed = old - new
        required_removed = {
            name
            for name in removed
            if not name.startswith("_") or name.endswith("_loop")
        }
        assert not required_removed, (
            f"{class_name}: public/*_loop methods removed since 48c0fee: "
            f"{sorted(required_removed)}"
        )
        unexplained = {
            name
            for name in removed
            if (class_name, name) not in ALLOWED_REMOVED
        }
        assert not unexplained, (
            f"{class_name}: methods removed without whitelist reason: {sorted(unexplained)}"
        )
        # Keep whitelist honest: it must describe real removals only.
        for (allowed_class, allowed_name) in ALLOWED_REMOVED:
            if allowed_class == class_name:
                assert allowed_name in removed, (
                    f"stale whitelist entry {allowed_class}.{allowed_name}"
                )
