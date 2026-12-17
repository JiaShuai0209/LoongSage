"""Pure state-machine tests for weight sync commit, audit and recovery."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from coda.delta_sync.config import WeightSyncSettings
from coda.delta_sync.receiver_rules import ReceiverRules
from coda.delta_sync.reports import (
    CommitConfirmation,
    EngineUpdateResult,
    ReportAuditResult,
    RolloutRankReport,
    WeightSyncReport,
)
from coda.delta_sync.types import FullSendReason
from coda.transfer_mesh.protocol import (
    ManifestEntry,
    SyncMode,
    TransferMode,
    manifest_digest,
)

_MODULE_PATH = (
    Path(__file__).resolve().parents[3] / "coda" / "controller" / "weight_sync_commit.py"
)
_spec = importlib.util.spec_from_file_location(
    "coda_controller_weight_sync_commit_under_test", _MODULE_PATH
)
_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _mod
assert _spec.loader is not None
_spec.loader.exec_module(_mod)
FetchedResult = _mod.FetchedResult
SyncPhase = _mod.SyncPhase
WeightSyncCommitStateMachine = _mod.WeightSyncCommitStateMachine
WeightSyncFailStop = _mod.WeightSyncFailStop
KillConfirmationError = _mod.KillConfirmationError
collect_with_timeout = _mod.collect_with_timeout
terminate_and_confirm = _mod.terminate_and_confirm
execute_recovery = _mod.execute_recovery


def _settings(**overrides):
    base = dict(
        train_world_size=2,
        rollout_world_size=2,
        rollout_engine_count=2,
        mode=TransferMode.C,
        protocol_version=2,
        timeout_seconds=5.0,
        audit_freq=0,
        use_fault_tolerance=True,
        dense_fallback_byte_ratio=0.8,
    )
    base.update(overrides)
    return WeightSyncSettings(**base)


def _rules():
    manifest = [ManifestEntry(0, "a", (2,), "torch.float32")]
    return ReceiverRules(
        manifest_digest=manifest_digest(manifest),
        non_direct_tensor_ids=(),
        dependency_groups=(),
        unconsumed_tensor_ids=(),
    )


def _receiver_reports(
    plan,
    *,
    success=True,
    attempt=None,
    target=None,
    sync_mode=None,
    audit_ok=None,
    include_rules=True,
):
    attempt = plan.attempt_id if attempt is None else attempt
    target = plan.target_version if target is None else target
    mode = plan.sync_mode if sync_mode is None else sync_mode
    rules = _rules() if mode is SyncMode.FULL and include_rules else None
    audit = None if audit_ok is None else ReportAuditResult(ok=audit_ok)
    return [
        RolloutRankReport(
            rank=2 + index,
            attempt_id=attempt,
            target_version=target,
            success=success,
            error="" if success else "receiver failed",
            sync_mode=mode,
            receiver_rules=rules,
            audit_result=audit,
        )
        for index in range(2)
    ]


def _train_items(
    plan,
    *,
    reports=None,
    source_rank=0,
    train_success=True,
    error="",
    receiver_failure="",
    receiver_failed_ranks=(),
    attempt=None,
    target=None,
):
    attempt = plan.attempt_id if attempt is None else attempt
    target = plan.target_version if target is None else target
    items = []
    for rank in range(2):
        is_source = rank == source_rank
        rollout_reports = list(reports) if (is_source and reports is not None) else []
        report = WeightSyncReport(
            rank=rank,
            is_broadcast_source=is_source,
            attempt_id=attempt,
            target_version=target,
            mode=plan.mode,
            sync_mode=plan.sync_mode,
            train_success=train_success,
            success=bool(
                train_success and not (is_source and receiver_failure)
            ),
            error=error if not train_success else "",
            receiver_failure=receiver_failure if is_source else "",
            receiver_failed_ranks=(
                tuple(receiver_failed_ranks) if is_source else ()
            ),
            rollout_reports=rollout_reports,
        )
        items.append(FetchedResult(tag="train", index=rank, value=report))
    return items


def _engine_items(
    plan,
    *,
    success=True,
    update_success=True,
    end_success=True,
    attempt=None,
    engine_ids=(0, 1),
):
    attempt = plan.attempt_id if attempt is None else attempt
    items = []
    for engine_id in engine_ids:
        ok = bool(success and update_success and end_success)
        items.append(
            FetchedResult(
                tag="rollout",
                index=engine_id,
                value=EngineUpdateResult(
                    engine_id=engine_id,
                    rank_base=engine_id,
                    attempt_id=attempt,
                    target_version=plan.target_version,
                    success=ok,
                    update_success=bool(update_success),
                    end_success=bool(end_success),
                    message="" if ok else "engine failed",
                ),
            )
        )
    return items


def _commit_items(plan, *, success=True, attempt=None, target=None):
    attempt = plan.attempt_id if attempt is None else attempt
    target = plan.target_version if target is None else target
    return [
        FetchedResult(
            tag="commit",
            index=rank,
            value=CommitConfirmation(
                rank=rank,
                attempt_id=attempt,
                target_version=target,
                success=success,
                committed=success,
                error="" if success else "not committed",
            ),
        )
        for rank in range(2)
    ]


def _post_commit_plan(plan):
    return plan


def _ready_state(**settings):
    state = WeightSyncCommitStateMachine(_settings(**settings))
    plan = state.begin_round(target_version=1)
    assert plan.sync_mode is SyncMode.FULL
    outcome = state.evaluate_round(
        plan,
        train_results=_train_items(plan, reports=_receiver_reports(plan)),
        rollout_results=_engine_items(plan),
    )
    assert outcome.success, outcome.error
    state.commit_round(plan, _commit_items(plan))
    assert state.committed_version == 1
    if state.awaiting_audit:
        audit_plan = state.begin_audit_round()
        outcome = state.evaluate_round(
            audit_plan,
            train_results=_train_items(
                audit_plan,
                reports=_receiver_reports(audit_plan, audit_ok=True),
            ),
            rollout_results=_engine_items(audit_plan),
        )
        assert outcome.success, outcome.error
        state.complete_audit_round(audit_plan, outcome)
    return state


def test_all_success_advances_only_after_commit_confirmations():
    state = WeightSyncCommitStateMachine(_settings())
    plan1 = state.begin_round(target_version=1)
    assert plan1.sync_mode is SyncMode.FULL
    assert plan1.force_full_reason is FullSendReason.MANDATORY_RELOAD
    outcome = state.evaluate_round(
        plan1,
        train_results=_train_items(plan1, reports=_receiver_reports(plan1)),
        rollout_results=_engine_items(plan1),
    )
    assert outcome.success
    assert state.committed_version == 0
    assert state.commit_round(plan1, _commit_items(plan1)) is True
    assert state.committed_version == 1
    assert state.allow_sampling() and state.allow_training()
    plan2 = state.begin_round()
    assert plan2.target_version == 2
    assert plan2.base_version == 1
    assert plan2.sync_mode is SyncMode.DELTA
    assert plan2.attempt_id == plan1.attempt_id + 1


@pytest.mark.parametrize(
    "failure_kind",
    ["rollout_success_false", "rollout_end_false", "rollout_timeout"],
)
def test_inference_failure_never_commits_and_recovers_same_target_full(failure_kind):
    state = _ready_state()
    plan = state.begin_round()
    assert plan.sync_mode is SyncMode.DELTA
    train = _train_items(plan, reports=_receiver_reports(plan))
    rollout = _engine_items(plan)
    if failure_kind == "rollout_success_false":
        rollout[1].value.update_success = False
        rollout[1].value.success = False
        rollout[1].value.message = "update failed"
    elif failure_kind == "rollout_end_false":
        rollout[0].value.end_success = False
        rollout[0].value.success = False
        rollout[0].value.message = "end failed"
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
    assert recovery.force_full_reason is FullSendReason.RECOVERY_FULL
    expected_engine = 0 if failure_kind == "rollout_end_false" else 1
    assert recovery.failed_engine_ids == (expected_engine,)

    recovery_plan = state.begin_round()
    assert recovery_plan.is_recovery
    assert recovery_plan.target_version == plan.target_version
    assert recovery_plan.sync_mode is SyncMode.FULL
    assert recovery_plan.recreate is True
    assert recovery_plan.table_epoch == recovery.table_epoch
    assert recovery_plan.attempt_id == plan.attempt_id + 1
    assert not state.allow_sampling()
    outcome2 = state.evaluate_round(
        recovery_plan,
        train_results=_train_items(
            recovery_plan, reports=_receiver_reports(recovery_plan)
        ),
        rollout_results=_engine_items(recovery_plan),
    )
    assert outcome2.success
    state.commit_round(recovery_plan, _commit_items(recovery_plan))
    assert state.committed_version == plan.target_version
    assert state.allow_sampling()
    next_plan = state.begin_round()
    assert next_plan.target_version == plan.target_version + 1
    assert next_plan.sync_mode is SyncMode.DELTA
    assert next_plan.table_epoch == recovery.table_epoch


def test_training_timeout_or_failure_fail_stops_even_with_fault_tolerance():
    state = _ready_state()
    plan = state.begin_round()
    train = _train_items(plan, reports=_receiver_reports(plan))
    train[1] = FetchedResult(tag="train", index=1, pending=True)
    outcome = state.evaluate_round(
        plan,
        train_results=train,
        rollout_results=_engine_items(plan),
        timed_out=True,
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


def test_training_report_own_error_fail_stops():
    state = _ready_state()
    plan = state.begin_round()
    train = _train_items(
        plan,
        reports=_receiver_reports(plan),
        train_success=False,
        error="export failed",
    )
    outcome = state.evaluate_round(
        plan, train_results=train, rollout_results=_engine_items(plan)
    )
    assert not outcome.success
    assert outcome.failure_side == "training"
    assert "export failed" in outcome.error
    with pytest.raises(WeightSyncFailStop):
        state.fail_round(plan, outcome)


def test_inference_failure_without_fault_tolerance_fail_stops():
    state = _ready_state(use_fault_tolerance=False)
    plan = state.begin_round()
    rollout = _engine_items(plan)
    rollout[0].value.success = False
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
    reports = _receiver_reports(plan)
    if kind == "receiver_report_failed":
        reports[1].success = False
        reports[1].error = "apply failed"
    elif kind == "receiver_report_old_attempt":
        reports[0].attempt_id = plan.attempt_id - 1
    else:
        reports = []
    train = _train_items(plan, reports=reports)
    rollout = _engine_items(plan)
    assert all(item.value.success for item in rollout)
    outcome = state.evaluate_round(
        plan, train_results=train, rollout_results=rollout
    )
    assert not outcome.success
    assert outcome.failure_side == "inference"
    assert state.committed_version == 1
    if kind == "receiver_report_failed":
        assert outcome.failed_engine_ids == (1,)
        assert outcome.failed_receiver_ranks == (3,)


def test_receiver_failure_in_source_report_is_inference_not_training():
    state = _ready_state()
    plan = state.begin_round()
    reports = _receiver_reports(plan)
    reports[1].success = False
    reports[1].error = "apply failed"
    train = _train_items(
        plan,
        reports=reports,
        train_success=True,
        receiver_failure="rollout rank 3 reported failure: apply failed",
        receiver_failed_ranks=(3,),
    )
    rollout = _engine_items(plan)  # HTTP update + end both success
    outlier = None
    outlier = state.evaluate_round(
        plan, train_results=train, rollout_results=rollout
    )
    assert not outlier.success
    assert outlier.failure_side == "inference"
    assert outlier.failed_engine_ids == (1,)
    assert state.committed_version == 1
    recovery = state.fail_round(plan, outlier)
    assert recovery.failed_engine_ids == (1,)
    assert recovery.recreate and recovery.force_full_reason is FullSendReason.RECOVERY_FULL
    assert state.awaiting_recovery
    assert not state.allow_sampling()


def test_stale_old_attempt_result_is_discarded_and_cannot_advance():
    state = _ready_state()
    plan = state.begin_round()
    train = _train_items(plan, reports=_receiver_reports(plan))
    rollout = _engine_items(plan, attempt=plan.attempt_id - 1)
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
        rollout_results=_engine_items(plan),
    )
    assert outcome.success
    with pytest.raises(WeightSyncFailStop):
        state.commit_round(plan, _commit_items(plan, attempt=plan.attempt_id - 1))
    assert state.committed_version == 0

    state = WeightSyncCommitStateMachine(_settings())
    plan = state.begin_round(target_version=1)
    state.evaluate_round(
        plan,
        train_results=_train_items(plan, reports=_receiver_reports(plan)),
        rollout_results=_engine_items(plan),
    )
    with pytest.raises(WeightSyncFailStop):
        state.commit_round(plan, _commit_items(plan)[:1])
    assert state.committed_version == 0

    state = WeightSyncCommitStateMachine(_settings())
    plan = state.begin_round(target_version=1)
    state.evaluate_round(
        plan,
        train_results=_train_items(plan, reports=_receiver_reports(plan)),
        rollout_results=_engine_items(plan),
    )
    with pytest.raises(WeightSyncFailStop):
        state.commit_round(plan, _commit_items(plan, success=False))
    assert state.committed_version == 0

    # commit timeout -> pending confirmation is a training-side failure
    state = WeightSyncCommitStateMachine(_settings())
    plan = state.begin_round(target_version=1)
    state.evaluate_round(
        plan,
        train_results=_train_items(plan, reports=_receiver_reports(plan)),
        rollout_results=_engine_items(plan),
    )
    pending_commit = _commit_items(plan)
    pending_commit[1] = FetchedResult(tag="commit", index=1, pending=True)
    with pytest.raises(WeightSyncFailStop):
        state.commit_round(plan, pending_commit)
    assert state.committed_version == 0
    assert state.phase is SyncPhase.FAILED


def test_audit_round_runs_after_delta_commit_and_does_not_advance_version():
    state = _ready_state(audit_freq=1)
    # _ready_state committed the initial FULL round (round_number=1)
    plan_delta = state.begin_round()
    assert plan_delta.round_number == 2
    assert plan_delta.sync_mode is SyncMode.DELTA
    assert plan_delta.audit_due_after is True
    outcome = state.evaluate_round(
        plan_delta,
        train_results=_train_items(
            plan_delta, reports=_receiver_reports(plan_delta)
        ),
        rollout_results=_engine_items(plan_delta),
    )
    assert outcome.success
    state.commit_round(plan_delta, _commit_items(plan_delta))
    assert state.committed_version == 2
    assert state.awaiting_audit
    assert not state.allow_sampling()

    version_before_audit = state.committed_version
    audit_plan = state.begin_audit_round()
    assert audit_plan.audit_round is True
    assert audit_plan.sync_mode is SyncMode.FULL
    assert audit_plan.target_version == plan_delta.target_version
    assert audit_plan.attempt_id > plan_delta.attempt_id
    assert audit_plan.force_full_reason is FullSendReason.AUDIT_ROUND
    audit_outcome = state.evaluate_round(
        audit_plan,
        train_results=_train_items(
            audit_plan,
            reports=_receiver_reports(audit_plan, audit_ok=True),
        ),
        rollout_results=_engine_items(audit_plan),
    )
    assert audit_outcome.success
    # audit transfer itself must never go through commit_round
    with pytest.raises(WeightSyncFailStop):
        state.commit_round(audit_plan, _commit_items(audit_plan))
    # use a fresh state check for completion path
    state2 = _ready_state(audit_freq=1)
    p = state2.begin_round()
    state2.evaluate_round(
        p,
        train_results=_train_items(p, reports=_receiver_reports(p)),
        rollout_results=_engine_items(p),
    )
    state2.commit_round(p, _commit_items(p))
    ap = state2.begin_audit_round()
    assert state2.committed_version == version_before_audit
    ao = state2.evaluate_round(
        ap,
        train_results=_train_items(
            ap, reports=_receiver_reports(ap, audit_ok=True)
        ),
        rollout_results=_engine_items(ap),
    )
    assert ao.success
    state2.complete_audit_round(ap, ao)
    assert state2.committed_version == version_before_audit
    assert state2.allow_sampling()
    next_plan = state2.begin_round()
    assert next_plan.target_version == version_before_audit + 1
    assert next_plan.sync_mode is SyncMode.DELTA


def test_audit_mismatch_blocks_and_recovers_without_advancing_version():
    state = _ready_state(audit_freq=1)
    plan = state.begin_round()
    state.evaluate_round(
        plan,
        train_results=_train_items(plan, reports=_receiver_reports(plan)),
        rollout_results=_engine_items(plan),
    )
    state.commit_round(plan, _commit_items(plan))
    committed_after_delta = state.committed_version
    audit_plan = state.begin_audit_round()
    audit_outcome = state.evaluate_round(
        audit_plan,
        train_results=_train_items(
            audit_plan,
            reports=_receiver_reports(audit_plan, audit_ok=False),
        ),
        rollout_results=_engine_items(audit_plan),
    )
    assert not audit_outcome.success
    assert audit_outcome.failure_side == "inference"
    recovery = state.fail_round(audit_plan, audit_outcome)
    assert state.committed_version == committed_after_delta
    assert recovery.target_version == committed_after_delta
    assert recovery.table_epoch == audit_plan.table_epoch + 1
    assert recovery.recreate is True
    assert not state.allow_sampling()
    recovery_plan = state.begin_round()
    assert recovery_plan.is_recovery
    assert recovery_plan.target_version == committed_after_delta
    assert recovery_plan.sync_mode is SyncMode.FULL
    out = state.evaluate_round(
        recovery_plan,
        train_results=_train_items(
            recovery_plan, reports=_receiver_reports(recovery_plan)
        ),
        rollout_results=_engine_items(recovery_plan),
    )
    assert out.success
    state.commit_round(recovery_plan, _commit_items(recovery_plan))
    assert state.committed_version == committed_after_delta
    assert state.allow_sampling()
    assert state.begin_round().sync_mode is SyncMode.DELTA


def test_audit_result_ok_false_never_commits_regular_round():
    state = _ready_state()
    plan = state.begin_round()
    reports = _receiver_reports(plan, audit_ok=False)
    outcome = state.evaluate_round(
        plan,
        train_results=_train_items(plan, reports=reports),
        rollout_results=_engine_items(plan),
    )
    assert not outcome.success
    assert outcome.failure_side == "inference"
    assert "audit mismatch" in outcome.error
    assert state.committed_version == 1


def test_new_engines_and_rule_change_force_full():
    state = _ready_state()
    plan_new = state.begin_round(new_engines=True)
    assert plan_new.sync_mode is SyncMode.FULL
    assert plan_new.recreate is True
    assert plan_new.force_full_reason is FullSendReason.MANDATORY_RELOAD
    outcome = state.evaluate_round(
        plan_new,
        train_results=_train_items(plan_new, reports=_receiver_reports(plan_new)),
        rollout_results=_engine_items(plan_new),
    )
    assert outcome.success
    state.commit_round(plan_new, _commit_items(plan_new))
    plan_delta = state.begin_round()
    assert plan_delta.sync_mode is SyncMode.DELTA
    rules = _rules()
    rules = ReceiverRules(
        manifest_digest=rules.manifest_digest,
        non_direct_tensor_ids=(0,),
    )
    plan_rules = state.begin_round(receiver_rules=rules.to_dict())
    assert plan_rules.sync_mode is SyncMode.FULL
    assert plan_rules.force_full_reason is FullSendReason.RECEIVER_RULES_CHANGED


def test_non_delta_config_always_full():
    state = WeightSyncCommitStateMachine(
        _settings(mode=TransferMode.A, protocol_version=1)
    )
    plan = state.begin_round()
    assert plan.sync_mode is SyncMode.FULL
    assert plan.force_full_reason is FullSendReason.DELTA_DISABLED
    state_b = WeightSyncCommitStateMachine(
        _settings(mode=TransferMode.B, protocol_version=1)
    )
    assert state_b.begin_round().force_full_reason is FullSendReason.DELTA_DISABLED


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


def test_kill_confirmation_fail_closed_and_no_recovery_on_kill_error():
    calls = []

    def kill_fn(engine_id):
        calls.append(engine_id)

    def confirm_false(engine_id):
        return False

    with pytest.raises(KillConfirmationError):
        terminate_and_confirm([0, 1], kill_fn=kill_fn, confirm_fn=confirm_false)
    assert calls == [0, 1]

    def kill_raises(engine_id):
        raise RuntimeError("ray.kill failed")

    confirmed = []
    with pytest.raises(RuntimeError, match="ray.kill failed"):
        terminate_and_confirm(
            [0], kill_fn=kill_raises, confirm_fn=lambda e: confirmed.append(e) or True
        )
    assert confirmed == []

    terminate_and_confirm(
        [0], kill_fn=lambda e: calls.append(e), confirm_fn=lambda e: True
    )

    state = _ready_state()
    plan = state.begin_round()
    rollout = _engine_items(plan)
    rollout[0].value.success = False
    outcome = state.evaluate_round(
        plan,
        train_results=_train_items(plan, reports=_receiver_reports(plan)),
        rollout_results=rollout,
    )
    recovery = state.fail_round(plan, outcome)
    recovered = []

    def bad_kill(engine_ids):
        raise RuntimeError("ray.kill failed; engine not confirmed dead")

    with pytest.raises(RuntimeError, match="ray.kill failed"):
        execute_recovery(
            recovery, kill_fn=bad_kill, recover_fn=lambda: recovered.append(True)
        )
    assert recovered == []
    assert state.committed_version == 1


def test_execute_recovery_orders_kill_before_recover():
    state = _ready_state()
    plan = state.begin_round()
    rollout = _engine_items(plan)
    rollout[0].value.success = False
    outcome = state.evaluate_round(
        plan,
        train_results=_train_items(plan, reports=_receiver_reports(plan)),
        rollout_results=rollout,
    )
    recovery = state.fail_round(plan, outcome)
    order = []
    execute_recovery(
        recovery,
        kill_fn=lambda ids: order.append(("kill", tuple(ids))),
        recover_fn=lambda: order.append(("recover", None)),
    )
    assert [item[0] for item in order] == ["kill", "recover"]


def test_cross_node_single_replica_uses_one_http_receipt_for_16_ranks():
    settings = _settings(
        train_world_size=32,
        rollout_world_size=16,
        rollout_engine_count=1,
        use_fault_tolerance=True,
    )
    targets = [(0, 0)]
    state = WeightSyncCommitStateMachine(settings)

    def train_items(plan, reports):
        items = []
        for rank in range(32):
            items.append(
                FetchedResult(
                    tag="train",
                    index=rank,
                    value=WeightSyncReport(
                        rank=rank,
                        is_broadcast_source=(rank == 0),
                        attempt_id=plan.attempt_id,
                        target_version=plan.target_version,
                        mode=plan.mode,
                        sync_mode=plan.sync_mode,
                        train_success=True,
                        success=True,
                        rollout_reports=list(reports) if rank == 0 else [],
                    ),
                )
            )
        return items

    def reports_for(plan, *, fail_rank=None):
        return [
            RolloutRankReport(
                rank=32 + index,
                attempt_id=plan.attempt_id,
                target_version=plan.target_version,
                success=(32 + index != fail_rank),
                error="" if 32 + index != fail_rank else "rank failed",
                sync_mode=plan.sync_mode,
                receiver_rules=_rules() if plan.sync_mode is SyncMode.FULL else None,
            )
            for index in range(16)
        ]

    def engine_items(plan):
        return [
            FetchedResult(
                tag="rollout",
                index=0,
                value=EngineUpdateResult(
                    engine_id=0,
                    rank_base=0,
                    attempt_id=plan.attempt_id,
                    target_version=plan.target_version,
                    success=True,
                    update_success=True,
                    end_success=True,
                ),
            )
        ]

    plan = state.begin_round(target_version=1, rollout_targets=targets)
    outcome = state.evaluate_round(
        plan,
        train_results=train_items(plan, reports_for(plan)),
        rollout_results=engine_items(plan),
    )
    assert outcome.success, outcome.error
    commits = [
        FetchedResult(
            tag="commit",
            index=rank,
            value=CommitConfirmation(
                rank=rank,
                attempt_id=plan.attempt_id,
                target_version=plan.target_version,
                success=True,
                committed=True,
            ),
        )
        for rank in range(32)
    ]
    state.commit_round(plan, commits)
    assert state.committed_version == 1

    # Missing HTTP receipt (1 logical replica) -> inference failure, no commit.
    state2 = WeightSyncCommitStateMachine(settings)
    plan2 = state2.begin_round(target_version=1, rollout_targets=targets)
    missing = state2.evaluate_round(
        plan2,
        train_results=train_items(plan2, reports_for(plan2)),
        rollout_results=[],
    )
    assert not missing.success
    assert missing.failure_side == "inference"
    assert missing.failed_engine_ids == (0,)
    recovery = state2.fail_round(plan2, missing)
    assert recovery.failed_engine_ids == (0,)
    assert recovery.target_version == 1
    assert state2.committed_version == 0

    # One failed receiver rank on the two-node replica maps to the single engine.
    state3 = WeightSyncCommitStateMachine(settings)
    plan3 = state3.begin_round(target_version=1, rollout_targets=targets)
    failed = state3.evaluate_round(
        plan3,
        train_results=train_items(plan3, reports_for(plan3, fail_rank=40)),
        rollout_results=engine_items(plan3),
    )
    assert not failed.success
    assert failed.failure_side == "inference"
    assert failed.failed_receiver_ranks == (40,)
    assert failed.failed_engine_ids == (0,)
    assert state3.committed_version == 0


def test_engine_result_must_match_target_engine_id_and_rank_base():
    state = _ready_state()
    plan = state.begin_round()

    wrong_target = _engine_items(plan)
    wrong_target[0].value.target_version = 999
    outcome = state.evaluate_round(
        plan,
        train_results=_train_items(plan, reports=_receiver_reports(plan)),
        rollout_results=wrong_target,
    )
    assert not outcome.success
    assert outcome.failure_side == "inference"
    assert "target 999" in outcome.error
    assert state.committed_version == 1

    state = _ready_state()
    plan = state.begin_round()
    duplicate_engine = _engine_items(plan)
    duplicate_engine[1] = FetchedResult(
        tag="rollout",
        index=1,
        value=EngineUpdateResult(
            engine_id=0,
            rank_base=0,
            attempt_id=plan.attempt_id,
            target_version=plan.target_version,
            success=True,
            update_success=True,
            end_success=True,
        ),
    )
    outcome = state.evaluate_round(
        plan,
        train_results=_train_items(plan, reports=_receiver_reports(plan)),
        rollout_results=duplicate_engine,
    )
    assert not outcome.success
    assert "duplicate rollout engine id 0" in outcome.error or "missing rollout engine" in outcome.error
    assert state.committed_version == 1

    state = _ready_state()
    plan = state.begin_round()
    bad_base = _engine_items(plan)
    bad_base[0].value.rank_base = 7
    outcome = state.evaluate_round(
        plan,
        train_results=_train_items(plan, reports=_receiver_reports(plan)),
        rollout_results=bad_base,
    )
    assert not outcome.success
    assert "rank_base" in outcome.error


def test_train_and_commit_receipts_require_unique_complete_ranks():
    state = _ready_state()
    plan = state.begin_round()
    train = _train_items(plan, reports=_receiver_reports(plan))
    train[1].value.rank = 0  # duplicate rank 0 replaces missing rank 1
    outcome = state.evaluate_round(
        plan, train_results=train, rollout_results=_engine_items(plan)
    )
    assert not outcome.success
    assert outcome.failure_side == "training"
    assert "duplicate training rank 0" in outcome.error
    assert state.committed_version == 1

    state = _ready_state()
    plan = state.begin_round()
    outcome = state.evaluate_round(
        plan,
        train_results=_train_items(plan, reports=_receiver_reports(plan)),
        rollout_results=_engine_items(plan),
    )
    assert outcome.success
    commits = _commit_items(plan)
    commits[1].value.rank = 0  # duplicate commit rank 0 replaces missing rank 1
    with pytest.raises(WeightSyncFailStop):
        state.commit_round(plan, commits)
    assert state.committed_version == 1


def test_channel_meta_carries_configured_timeout():
    settings = _settings(timeout_seconds=12.5)
    state = WeightSyncCommitStateMachine(settings)
    plan = state.begin_round(target_version=1)
    meta = _mod.build_weight_sync_channel_meta(
        plan,
        settings,
        world_size=4,
        train_world_size=2,
        master_addr="127.0.0.1",
        gloo_port=29500,
        recreate=True,
    )
    assert meta.timeout == 12.5
    assert meta.recreate is True
    assert meta.attempt_id == plan.attempt_id
    assert meta.target_version == plan.target_version
    assert meta.mode is plan.mode
    assert meta.sync_mode is plan.sync_mode
