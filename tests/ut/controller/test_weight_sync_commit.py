"""Pure state-machine tests for weight sync commit and recovery (T7b)."""

from __future__ import annotations

import pytest

import importlib.util
from pathlib import Path

# Load the pure module directly: importing coda.controller executes its
# package __init__, which pulls rollout_sampler/omegaconf (absent here).
_MODULE_PATH = (
    Path(__file__).resolve().parents[3] / "coda" / "controller" / "weight_sync_commit.py"
)
_spec = importlib.util.spec_from_file_location(
    "coda_controller_weight_sync_commit_under_test", _MODULE_PATH
)
import sys
_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _mod
assert _spec.loader is not None
_spec.loader.exec_module(_mod)
FetchedResult = _mod.FetchedResult
SyncPhase = _mod.SyncPhase
WeightSyncCommitStateMachine = _mod.WeightSyncCommitStateMachine
WeightSyncFailStop = _mod.WeightSyncFailStop
WeightSyncSettings = _mod.WeightSyncSettings
collect_with_timeout = _mod.collect_with_timeout
from coda.delta_sync.receiver_rules import ReceiverRules
from coda.transfer_mesh.protocol import manifest_digest, ManifestEntry


def _settings(**overrides):
    base = dict(
        train_world_size=2,
        rollout_world_size=2,
        rollout_engine_count=2,
        mode="C",
        delta_enabled=True,
        protocol_version=2,
        timeout_seconds=5.0,
        audit_freq=0,
        use_fault_tolerance=True,
    )
    base.update(overrides)
    return WeightSyncSettings(**base)


def _report_dict(rank, attempt, target, *, mode="full", success=True, error="",
                 receiver_rules=None):
    return {
        "rank": rank,
        "attempt_id": attempt,
        "target_version": target,
        "success": success,
        "error": error,
        "sync_mode": mode,
        "receiver_rules": receiver_rules,
        "direct_stats": {},
        "peak_memory_bytes": 0,
        "audit_result": None,
    }


def _rules():
    manifest = [ManifestEntry(0, "a", (2,), "torch.float32")]
    return ReceiverRules(
        manifest_digest=manifest_digest(manifest),
        non_direct_tensor_ids=(),
        dependency_groups=(),
        unconsumed_tensor_ids=(),
    ).to_dict()


def _train_items(plan, *, reports=None, source_rank=0, success=True, attempt=None):
    attempt = plan.attempt_id if attempt is None else attempt
    items = []
    for rank in range(2):
        rollout_reports = []
        if rank == source_rank and reports is not None:
            rollout_reports = reports
        items.append(
            FetchedResult(
                tag="train",
                index=rank,
                value={
                    "rank": rank,
                    "attempt_id": attempt,
                    "target_version": plan.target_version,
                    "success": success,
                    "error": "" if success else "train failed",
                    "rollout_reports": rollout_reports,
                },
            )
        )
    return items


def _receiver_reports(plan, *, success=True, attempt=None, target=None, mode=None):
    attempt = plan.attempt_id if attempt is None else attempt
    target = plan.target_version if target is None else target
    mode = plan.sync_mode if mode is None else mode
    rules = _rules() if mode == "full" else None
    return [
        _report_dict(
            2 + index,
            attempt,
            target,
            mode=mode,
            success=success,
            error="" if success else "receiver failed",
            receiver_rules=rules,
        )
        for index in range(2)
    ]


def _rollout_items(plan, *, success=True, end_success=True, attempt=None):
    attempt = plan.attempt_id if attempt is None else attempt
    return [
        FetchedResult(
            tag="rollout",
            index=engine,
            value={
                "engine_id": engine,
                "rank_base": engine,
                "attempt_id": attempt,
                "target_version": plan.target_version,
                "success": bool(success and end_success),
                "update_success": bool(success),
                "end_success": bool(end_success),
                "message": "" if success and end_success else "engine failed",
            },
        )
        for engine in range(2)
    ]


def _commit_items(plan, *, success=True, attempt=None, target=None):
    attempt = plan.attempt_id if attempt is None else attempt
    target = plan.target_version if target is None else target
    return [
        FetchedResult(
            tag="commit",
            index=rank,
            value={
                "rank": rank,
                "attempt_id": attempt,
                "target_version": target,
                "success": success,
                "committed": success,
            },
        )
        for rank in range(2)
    ]


def _ready_state(**settings):
    state = WeightSyncCommitStateMachine(_settings(**settings))
    plan = state.begin_round(target_version=1)
    assert plan.sync_mode == "full"
    items = _train_items(plan, reports=_receiver_reports(plan))
    outcome = state.evaluate_round(
        plan, train_results=items, rollout_results=_rollout_items(plan)
    )
    assert outcome.success, outcome.error
    state.commit_round(plan, _commit_items(plan))
    assert state.committed_version == 1
    return state


def test_all_success_advances_only_after_commit_confirmations():
    state = WeightSyncCommitStateMachine(_settings())
    plan1 = state.begin_round(target_version=1)
    assert plan1.sync_mode == "full"
    assert plan1.force_full_reason == "MANDATORY_RELOAD"
    outcome = state.evaluate_round(
        plan1,
        train_results=_train_items(plan1, reports=_receiver_reports(plan1)),
        rollout_results=_rollout_items(plan1),
    )
    assert outcome.success
    assert state.committed_version == 0  # not advanced before commit barrier
    assert state.commit_round(plan1, _commit_items(plan1)) is True
    assert state.committed_version == 1
    assert state.allow_sampling() and state.allow_training()

    plan2 = state.begin_round()
    assert plan2.target_version == 2
    assert plan2.base_version == 1
    assert plan2.sync_mode == "delta"
    assert plan2.attempt_id == plan1.attempt_id + 1


def test_first_round_uses_full_and_recovery_then_delta():
    state = WeightSyncCommitStateMachine(_settings())
    plan1 = state.begin_round(target_version=1)
    assert plan1.sync_mode == "full"
    outcome = state.evaluate_round(
        plan1,
        train_results=_train_items(plan1, reports=_receiver_reports(plan1)),
        rollout_results=_rollout_items(plan1),
    )
    assert outcome.success
    state.commit_round(plan1, _commit_items(plan1))
    plan2 = state.begin_round()
    assert plan2.sync_mode == "delta"


@pytest.mark.parametrize(
    "failure_kind",
    ["rollout_success_false", "rollout_end_false", "rollout_timeout"],
)
def test_inference_failure_never_commits_and_recovers_same_target_full(failure_kind):
    state = _ready_state()
    plan = state.begin_round()
    assert plan.sync_mode == "delta"
    reports = _receiver_reports(plan)
    train = _train_items(plan, reports=reports)
    rollout = _rollout_items(plan)
    if failure_kind == "rollout_success_false":
        rollout[1].value["success"] = False
        rollout[1].value["update_success"] = False
        rollout[1].value["message"] = "update failed"
    elif failure_kind == "rollout_end_false":
        rollout[0].value["success"] = False
        rollout[0].value["end_success"] = False
        rollout[0].value["message"] = "end failed"
    else:
        rollout[1] = FetchedResult(tag="rollout", index=1, pending=True)
    outcome = state.evaluate_round(
        plan, train_results=train, rollout_results=rollout, timed_out=True
    )
    assert not outcome.success
    assert outcome.failure_side == "inference"
    recovery = state.fail_round(plan, outcome)
    assert state.committed_version == 1
    assert state.awaiting_recovery
    assert not state.allow_sampling() and not state.allow_training()
    assert recovery.target_version == plan.target_version
    assert recovery.table_epoch == plan.table_epoch + 1
    assert recovery.recreate is True
    assert recovery.force_full_reason == "RECOVERY_FULL"
    assert recovery.failed_engine_ids == (1,) if failure_kind != "rollout_end_false" else (0,)

    recovery_plan = state.begin_round()
    assert recovery_plan.is_recovery
    assert recovery_plan.target_version == plan.target_version
    assert recovery_plan.sync_mode == "full"
    assert recovery_plan.recreate is True
    assert recovery_plan.table_epoch == recovery.table_epoch
    assert recovery_plan.attempt_id == plan.attempt_id + 1
    outcome2 = state.evaluate_round(
        recovery_plan,
        train_results=_train_items(
            recovery_plan, reports=_receiver_reports(recovery_plan)
        ),
        rollout_results=_rollout_items(recovery_plan),
    )
    assert outcome2.success
    state.commit_round(recovery_plan, _commit_items(recovery_plan))
    assert state.committed_version == plan.target_version
    assert state.allow_sampling()
    next_plan = state.begin_round()
    assert next_plan.target_version == plan.target_version + 1
    assert next_plan.sync_mode == "delta"
    assert next_plan.table_epoch == recovery.table_epoch


def test_training_timeout_or_failure_fail_stops_even_with_fault_tolerance():
    state = _ready_state()
    plan = state.begin_round()
    train = _train_items(plan, reports=_receiver_reports(plan))
    train[1] = FetchedResult(tag="train", index=1, pending=True)
    outcome = state.evaluate_round(
        plan, train_results=train, rollout_results=_rollout_items(plan), timed_out=True
    )
    assert not outcome.success
    assert outcome.failure_side == "training"
    with pytest.raises(WeightSyncFailStop):
        state.fail_round(plan, outcome)
    assert state.phase is SyncPhase.FAILED
    assert not state.allow_sampling()
    with pytest.raises(WeightSyncFailStop):
        state.begin_round()
    assert state.committed_version == 1


def test_inference_failure_without_fault_tolerance_fail_stops():
    state = _ready_state(use_fault_tolerance=False)
    plan = state.begin_round()
    rollout = _rollout_items(plan)
    rollout[0].value["success"] = False
    outcome = state.evaluate_round(
        plan,
        train_results=_train_items(plan, reports=_receiver_reports(plan)),
        rollout_results=rollout,
    )
    assert not outcome.success
    assert outcome.failure_side == "inference"
    with pytest.raises(WeightSyncFailStop):
        state.fail_round(plan, outcome)
    assert not state.allow_sampling()
    assert state.committed_version == 1


@pytest.mark.parametrize(
    "kind",
    ["receiver_report_failed", "receiver_report_old_attempt", "missing_reports"],
)
def test_http_success_with_bad_or_missing_reports_never_commits(kind):
    state = _ready_state()
    plan = state.begin_round()
    assert plan.sync_mode == "delta"
    reports = _receiver_reports(plan)
    if kind == "receiver_report_failed":
        reports[1]["success"] = False
        reports[1]["error"] = "apply failed"
    elif kind == "receiver_report_old_attempt":
        reports[0]["attempt_id"] = plan.attempt_id - 1
    else:
        reports = []
    train = _train_items(plan, reports=reports)
    rollout = _rollout_items(plan)  # HTTP update + end both report success
    assert all(item.value["success"] for item in rollout)
    outcome = state.evaluate_round(
        plan, train_results=train, rollout_results=rollout
    )
    assert not outcome.success
    assert outcome.failure_side == "inference"
    assert state.committed_version == 1
    if kind == "receiver_report_failed":
        assert outcome.failed_engine_ids == (1,)


def test_stale_old_attempt_result_is_discarded_and_cannot_advance():
    state = _ready_state()
    plan = state.begin_round()
    train = _train_items(plan, reports=_receiver_reports(plan))
    rollout = _rollout_items(plan, attempt=plan.attempt_id - 1)
    outcome = state.evaluate_round(
        plan, train_results=train, rollout_results=rollout
    )
    assert not outcome.success
    assert outcome.stale_results >= 1
    assert state.committed_version == 1


def test_commit_barrier_requires_matching_attempt_and_confirmations():
    state = WeightSyncCommitStateMachine(_settings())
    plan = state.begin_round(target_version=1)
    outcome = state.evaluate_round(
        plan,
        train_results=_train_items(plan, reports=_receiver_reports(plan)),
        rollout_results=_rollout_items(plan),
    )
    assert outcome.success
    with pytest.raises(WeightSyncFailStop):
        state.commit_round(plan, _commit_items(plan, attempt=plan.attempt_id - 1))
    assert state.committed_version == 0

    state = WeightSyncCommitStateMachine(_settings())
    plan = state.begin_round(target_version=1)
    outcome = state.evaluate_round(
        plan,
        train_results=_train_items(plan, reports=_receiver_reports(plan)),
        rollout_results=_rollout_items(plan),
    )
    assert outcome.success
    with pytest.raises(WeightSyncFailStop):
        state.commit_round(plan, _commit_items(plan)[:1])
    assert state.committed_version == 0

    state = WeightSyncCommitStateMachine(_settings())
    plan = state.begin_round(target_version=1)
    outcome = state.evaluate_round(
        plan,
        train_results=_train_items(plan, reports=_receiver_reports(plan)),
        rollout_results=_rollout_items(plan),
    )
    assert outcome.success
    with pytest.raises(WeightSyncFailStop):
        state.commit_round(plan, _commit_items(plan, success=False))
    assert state.committed_version == 0


def test_audit_round_new_engines_and_rule_change_force_full():
    state = _ready_state(audit_freq=2)
    # round 2 triggers audit and forces FULL
    plan_audit = state.begin_round()
    assert plan_audit.round_number == 2
    assert plan_audit.audit_round is True
    assert plan_audit.sync_mode == "full"
    assert plan_audit.force_full_reason == "AUDIT_ROUND"
    outcome = state.evaluate_round(
        plan_audit,
        train_results=_train_items(
            plan_audit, reports=_receiver_reports(plan_audit)
        ),
        rollout_results=_rollout_items(plan_audit),
    )
    assert outcome.success
    state.commit_round(plan_audit, _commit_items(plan_audit))

    state = _ready_state()
    plan_new = state.begin_round(new_engines=True)
    assert plan_new.sync_mode == "full"
    assert plan_new.recreate is True
    assert plan_new.force_full_reason == "MANDATORY_RELOAD"
    outcome = state.evaluate_round(
        plan_new,
        train_results=_train_items(plan_new, reports=_receiver_reports(plan_new)),
        rollout_results=_rollout_items(plan_new),
    )
    assert outcome.success
    state.commit_round(plan_new, _commit_items(plan_new))

    plan_delta = state.begin_round()
    assert plan_delta.sync_mode == "delta"
    rules = _rules()
    rules["non_direct_tensor_ids"] = [0]
    plan_rules = state.begin_round(receiver_rules=rules)
    assert plan_rules.sync_mode == "full"
    assert plan_rules.force_full_reason == "RECEIVER_RULES_CHANGED"


def test_non_delta_config_always_full():
    state = WeightSyncCommitStateMachine(
        _settings(mode="A", delta_enabled=False, protocol_version=1)
    )
    plan = state.begin_round()
    assert plan.sync_mode == "full"
    assert plan.force_full_reason == "DELTA_DISABLED"


def test_collect_with_timeout_separates_pending_errors_and_values():
    refs = ["a", "b", "c"]
    calls = []

    def wait_fn(items, timeout):
        calls.append((list(items), timeout))
        return ["a", "b"], ["c"]

    def get_fn(items):
        ref = items[0]
        if ref == "a":
            return [{"ok": True}]
        raise RuntimeError("boom")

    results, timed_out = collect_with_timeout(
        [("train", refs)],
        wait_fn=wait_fn,
        get_fn=get_fn,
        timeout_seconds=3.0,
    )
    assert timed_out is True
    assert calls == [(refs, 3.0)]
    items = results["train"]
    assert items[0].value == {"ok": True}
    assert "boom" in items[1].error
    assert items[2].pending is True
