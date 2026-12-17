"""Pure commit / recovery state machine for weight synchronization (T7b/T8).

No ray or omegaconf imports: the Controller injects wait/get and recovery
callbacks, which keeps the state machine unit-testable without those packages.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Mapping, Optional, Sequence

from coda.delta_sync.config import (
    DeltaSyncConfig,
    WeightSyncSettings,
    parse_delta_sync_config,
    required_config,
)
from coda.delta_sync.receiver_rules import ReceiverRules, receiver_rules_digest
from coda.delta_sync.reports import (
    CommitConfirmation,
    EngineUpdateResult,
    RolloutRankReport,
    WeightSyncReport,
    validate_rollout_reports,
)
from coda.delta_sync.types import FullSendReason
from coda.transfer_mesh.protocol import (
    LEGACY_PROTOCOL_VERSION,
    PROTOCOL_VERSION,
    SyncMode,
    TransferMode,
)

logger = logging.getLogger(__name__)


class WeightSyncFailStop(RuntimeError):
    """Unrecoverable weight-sync failure: the service must stop."""


class KillConfirmationError(RuntimeError):
    """An engine could not be killed and confirmed exited."""


class SyncPhase(str, Enum):
    READY = "ready"
    RECOVERING = "recovering"
    FAILED = "failed"


@dataclass(frozen=True)
class RoundPlan:
    attempt_id: int
    target_version: int
    base_version: int
    table_epoch: int
    group_epoch: int
    mode: TransferMode
    delta_enabled: bool
    protocol_version: int
    sync_mode: SyncMode
    recreate: bool
    audit_round: bool
    audit_due_after: bool
    receiver_rules: Optional[dict]
    receiver_rules_digest: str
    force_full_reason: Optional[FullSendReason]
    round_number: int
    is_recovery: bool
    new_engines: bool


@dataclass(frozen=True)
class FetchedResult:
    tag: str
    index: int
    value: Any = None
    error: str = ""
    pending: bool = False


@dataclass
class RoundOutcome:
    success: bool
    error: str = ""
    failure_side: str = ""  # "", "training", "inference"
    failed_engine_ids: tuple[int, ...] = ()
    failed_receiver_ranks: tuple[int, ...] = ()
    stale_results: int = 0
    timed_out: bool = False
    train_pending: int = 0
    rollout_pending: int = 0


@dataclass(frozen=True)
class RecoveryPlan:
    target_version: int
    table_epoch: int
    group_epoch: int
    recreate: bool
    force_full_reason: FullSendReason
    failed_engine_ids: tuple[int, ...]


def _ref_index(refs: Sequence[Any]) -> dict[Any, int]:
    mapping: dict[Any, int] = {}
    for index, ref in enumerate(refs):
        try:
            mapping[ref] = index
        except TypeError:
            mapping[id(ref)] = index
    return mapping


def _lookup(mapping: dict[Any, int], ref: Any) -> Optional[int]:
    if ref in mapping:
        return mapping[ref]
    return mapping.get(id(ref))


def collect_with_timeout(
    groups: Sequence[tuple[str, Sequence[Any]]],
    *,
    wait_fn: Callable[[list[Any], float], tuple[Sequence[Any], Sequence[Any]]],
    get_fn: Callable[[list[Any]], Sequence[Any]],
    timeout_seconds: float,
) -> tuple[dict[str, list[FetchedResult]], bool]:
    """Collect tagged asynchronous results with one timeout-bounded wait."""
    flat: list[tuple[str, int, Any]] = []
    for tag, refs in groups:
        for index, ref in enumerate(refs):
            flat.append((tag, index, ref))
    refs = [item[2] for item in flat]
    results: dict[str, list[FetchedResult]] = {
        tag: [
            FetchedResult(tag=tag, index=index, pending=True)
            for index in range(len(group_refs))
        ]
        for tag, group_refs in groups
    }
    if not flat:
        return results, False
    try:
        ready, pending = wait_fn(refs, float(timeout_seconds))
    except Exception as exc:  # top-level wait boundary; carried to evaluation
        logger.exception("ray.wait failed for weight sync refs")
        for tag, group_refs in groups:
            results[tag] = [
                FetchedResult(
                    tag=tag, index=index, error=f"wait failed: {exc}", pending=True
                )
                for index in range(len(group_refs))
            ]
        return results, True
    ref_to_pos = _ref_index(refs)
    ready_ids = set()
    for ref in ready:
        pos = _lookup(ref_to_pos, ref)
        if pos is not None:
            ready_ids.add(pos)
    for pos, (tag, index, ref) in enumerate(flat):
        if pos not in ready_ids:
            results[tag][index] = FetchedResult(tag=tag, index=index, pending=True)
            continue
        try:
            values = get_fn([ref])
            value = list(values)[0]
            if isinstance(value, BaseException):
                raise value
            results[tag][index] = FetchedResult(tag=tag, index=index, value=value)
        except Exception as exc:  # top-level result boundary; carried to evaluation
            logger.exception("fetching weight sync result %s:%d failed", tag, index)
            results[tag][index] = FetchedResult(
                tag=tag, index=index, error=f"{type(exc).__name__}: {exc}"
            )
    timed_out = bool(pending)
    return results, timed_out


def terminate_and_confirm(
    engine_ids: Sequence[int],
    *,
    kill_fn: Callable[[int], None],
    confirm_fn: Callable[[int], bool],
) -> None:
    """Kill each engine and independently confirm exit; fail closed otherwise."""
    for engine_id in engine_ids:
        kill_fn(int(engine_id))
    for engine_id in engine_ids:
        confirmed = bool(confirm_fn(int(engine_id)))
        if not confirmed:
            raise KillConfirmationError(
                f"engine {engine_id} is still alive after kill"
            )


def execute_recovery(
    recovery: RecoveryPlan,
    *,
    kill_fn: Callable[[Sequence[int]], None],
    recover_fn: Callable[[], None],
) -> None:
    """Run C3 recovery: kill+confirm first; only then rebuild engines."""
    kill_fn(recovery.failed_engine_ids)
    recover_fn()


def _rules_digest(rules: Optional[Mapping[str, Any]]) -> str:
    if not rules:
        return ""
    return receiver_rules_digest(ReceiverRules.from_dict(dict(rules)))


def _report_ranks_engine_map(
    rollout_results: Sequence[EngineUpdateResult], train_world_size: int
) -> list[tuple[int, int]]:
    pairs = []
    for result in rollout_results:
        pairs.append((int(train_world_size) + result.rank_base, result.engine_id))
    pairs.sort()
    return pairs


def _engine_for_rank(pairs: Sequence[tuple[int, int]], rank: int) -> Optional[int]:
    chosen = None
    for base, engine_id in pairs:
        if base <= rank:
            chosen = engine_id
        else:
            break
    return chosen


class WeightSyncCommitStateMachine:
    """Controller-side versioning, commit barrier and recovery state."""

    def __init__(
        self,
        settings: WeightSyncSettings,
        *,
        committed_version: int = 0,
    ) -> None:
        if settings.train_world_size <= 0 or settings.rollout_engine_count <= 0:
            raise ValueError("world sizes must be positive")
        self.settings = settings
        self.committed_version = int(committed_version)
        self.table_epoch = 0
        self.group_epoch = 0
        self.attempt_counter = 0
        self.round_number = 0
        self._rule_digest = ""
        self._receiver_rules: Optional[dict] = None
        self._last_round_all_committed = False
        self._last_committed_table_epoch: Optional[int] = None
        self._awaiting_recovery = False
        self._recovery_target: Optional[int] = None
        self._recovery_count = 0
        self._failed_stop_error: Optional[str] = None
        self._awaiting_audit = False
        self._pending_audit_plan: Optional[RoundPlan] = None

    @property
    def awaiting_recovery(self) -> bool:
        return self._awaiting_recovery

    @property
    def awaiting_audit(self) -> bool:
        return self._awaiting_audit

    @property
    def phase(self) -> SyncPhase:
        if self._failed_stop_error is not None:
            return SyncPhase.FAILED
        if self._awaiting_recovery:
            return SyncPhase.RECOVERING
        return SyncPhase.READY

    @property
    def recovery_target_version(self) -> Optional[int]:
        return self._recovery_target

    @property
    def receiver_rules(self) -> Optional[dict]:
        return self._receiver_rules

    @property
    def receiver_rules_digest(self) -> str:
        return self._rule_digest

    @property
    def failed_stop_error(self) -> Optional[str]:
        return self._failed_stop_error

    def allow_sampling(self) -> bool:
        return (
            self._failed_stop_error is None
            and not self._awaiting_recovery
            and not self._awaiting_audit
        )

    def allow_training(self) -> bool:
        return self.allow_sampling()

    @property
    def recovery_count(self) -> int:
        return self._recovery_count

    def begin_round(
        self,
        target_version: Optional[int] = None,
        *,
        new_engines: bool = False,
        receiver_rules: Optional[dict] = None,
    ) -> RoundPlan:
        if self._failed_stop_error is not None:
            raise WeightSyncFailStop(self._failed_stop_error)
        if self._awaiting_audit:
            raise RuntimeError(
                "previous round still requires its audit FULL transfer"
            )
        is_recovery = self._awaiting_recovery
        if is_recovery:
            recovery_target = self._recovery_target
            if target_version is not None and int(target_version) != recovery_target:
                raise ValueError(
                    f"recovery must resend target {recovery_target}, got {target_version}"
                )
            target = int(recovery_target)
            self._awaiting_recovery = False
        else:
            target = (
                self.committed_version + 1
                if target_version is None
                else int(target_version)
            )
            if target <= self.committed_version:
                raise ValueError(
                    f"target_version {target} must exceed committed_version "
                    f"{self.committed_version}"
                )
            self.round_number += 1
        self.attempt_counter += 1
        attempt = self.attempt_counter
        base = self.committed_version

        rules_changed = False
        if receiver_rules is not None:
            if not isinstance(receiver_rules, Mapping):
                raise TypeError("receiver_rules must be a mapping")
            new_rules = dict(receiver_rules)
            new_digest = _rules_digest(new_rules)
            rules_changed = new_digest != self._rule_digest and bool(
                self._rule_digest or new_digest
            )
            self._receiver_rules = new_rules
            self._rule_digest = new_digest

        recreate = bool(new_engines or is_recovery)
        if recreate and not is_recovery:
            self.group_epoch += 1

        force_reason: Optional[FullSendReason] = None
        if is_recovery:
            force_reason = FullSendReason.RECOVERY_FULL
        elif not self.settings.delta_capable:
            force_reason = FullSendReason.DELTA_DISABLED
        elif new_engines:
            force_reason = FullSendReason.MANDATORY_RELOAD
        elif rules_changed:
            force_reason = FullSendReason.RECEIVER_RULES_CHANGED
        elif (
            not self._last_round_all_committed
            or self._last_committed_table_epoch != self.table_epoch
        ):
            force_reason = FullSendReason.MANDATORY_RELOAD

        if self.settings.delta_capable and force_reason is None:
            sync_mode = SyncMode.DELTA
        else:
            sync_mode = SyncMode.FULL
            if force_reason is None:
                force_reason = FullSendReason.DELTA_DISABLED
        if not self.settings.delta_capable:
            sync_mode = SyncMode.FULL

        audit_due = (
            self.settings.audit_freq > 0
            and not is_recovery
            and self.round_number % self.settings.audit_freq == 0
        )
        audit_due_after = bool(audit_due and sync_mode is SyncMode.DELTA)

        return RoundPlan(
            attempt_id=attempt,
            target_version=target,
            base_version=base,
            table_epoch=self.table_epoch,
            group_epoch=self.group_epoch,
            mode=self.settings.mode,
            delta_enabled=self.settings.delta_enabled,
            protocol_version=int(self.settings.protocol_version),
            sync_mode=sync_mode,
            recreate=recreate,
            audit_round=False,
            audit_due_after=audit_due_after,
            receiver_rules=self._receiver_rules,
            receiver_rules_digest=self._rule_digest,
            force_full_reason=force_reason,
            round_number=self.round_number,
            is_recovery=is_recovery,
            new_engines=bool(new_engines),
        )

    def begin_audit_round(self) -> RoundPlan:
        """Start the audit FULL transfer after a DELTA commit (same target)."""
        if self._failed_stop_error is not None:
            raise WeightSyncFailStop(self._failed_stop_error)
        if not self._awaiting_audit or self._pending_audit_plan is None:
            raise RuntimeError("no audit round is pending")
        source = self._pending_audit_plan
        self.attempt_counter += 1
        return RoundPlan(
            attempt_id=self.attempt_counter,
            target_version=source.target_version,
            base_version=source.base_version,
            table_epoch=source.table_epoch,
            group_epoch=source.group_epoch,
            mode=source.mode,
            delta_enabled=source.delta_enabled,
            protocol_version=source.protocol_version,
            sync_mode=SyncMode.FULL,
            recreate=False,
            audit_round=True,
            audit_due_after=False,
            receiver_rules=source.receiver_rules,
            receiver_rules_digest=source.receiver_rules_digest,
            force_full_reason=FullSendReason.AUDIT_ROUND,
            round_number=source.round_number,
            is_recovery=False,
            new_engines=False,
        )

    def complete_audit_round(self, plan: RoundPlan, outcome: RoundOutcome) -> bool:
        if not plan.audit_round:
            raise ValueError("complete_audit_round requires an audit plan")
        if not outcome.success:
            raise ValueError("audit round did not succeed")
        self._awaiting_audit = False
        self._pending_audit_plan = None
        return True

    def evaluate_round(
        self,
        plan: RoundPlan,
        *,
        train_results: Sequence[FetchedResult],
        rollout_results: Sequence[FetchedResult],
        timed_out: bool = False,
    ) -> RoundOutcome:
        settings = self.settings
        train_failure = ""
        inference_failure = ""
        stale = 0
        train_pending = sum(1 for item in train_results if item.pending)
        rollout_pending = sum(1 for item in rollout_results if item.pending)
        failed_engines: set[int] = set()
        failed_ranks: set[int] = set()
        reported_receiver_failure: list[str] = []
        engine_results = [
            item.value
            for item in rollout_results
            if item.value is not None and not item.pending and not item.error
        ]
        engine_pairs = _report_ranks_engine_map(
            [value for value in engine_results if isinstance(value, EngineUpdateResult)],
            settings.train_world_size,
        )
        if len(train_results) != settings.train_world_size:
            train_failure = (
                f"expected {settings.train_world_size} training results, got "
                f"{len(train_results)}"
            )
        if len(rollout_results) != settings.rollout_engine_count:
            inference_failure = (
                f"expected {settings.rollout_engine_count} rollout results, got "
                f"{len(rollout_results)}"
            )

        combined_reports: list[RolloutRankReport] = []
        for item in train_results:
            if item.pending:
                train_failure = train_failure or f"training rank {item.index} pending"
                continue
            if item.error:
                train_failure = train_failure or (
                    f"training rank {item.index} failed: {item.error}"
                )
                continue
            result = item.value
            if not isinstance(result, WeightSyncReport):
                raise TypeError(
                    f"training result must be WeightSyncReport, got "
                    f"{type(result).__name__}"
                )
            if result.attempt_id != plan.attempt_id:
                stale += 1
                train_failure = train_failure or (
                    f"stale training attempt {result.attempt_id} != {plan.attempt_id}"
                )
                continue
            if not result.train_success:
                train_failure = train_failure or (
                    f"training rank {item.index} failed: {result.error}"
                )
                continue
            if result.target_version != plan.target_version:
                train_failure = train_failure or (
                    f"training rank {item.index} target {result.target_version} != "
                    f"{plan.target_version}"
                )
                continue
            combined_reports.extend(result.rollout_reports)
            if result.receiver_failure:
                reported_receiver_failure.append(result.receiver_failure)
                failed_ranks.update(int(r) for r in result.receiver_failed_ranks)

        for item in rollout_results:
            if item.pending:
                inference_failure = inference_failure or (
                    f"rollout engine {item.index} pending"
                )
                failed_engines.add(int(item.index))
                continue
            if item.error:
                inference_failure = inference_failure or (
                    f"rollout engine {item.index} failed: {item.error}"
                )
                failed_engines.add(int(item.index))
                continue
            result = item.value
            if not isinstance(result, EngineUpdateResult):
                raise TypeError(
                    f"rollout result must be EngineUpdateResult, got "
                    f"{type(result).__name__}"
                )
            if result.attempt_id != plan.attempt_id:
                stale += 1
                inference_failure = inference_failure or (
                    f"stale rollout attempt {result.attempt_id} != {plan.attempt_id}"
                )
                failed_engines.add(int(result.engine_id))
                continue
            if not result.success or not result.update_success or not result.end_success:
                inference_failure = inference_failure or (
                    f"rollout engine {result.engine_id} failed: {result.message}"
                )
                failed_engines.add(int(result.engine_id))
                continue

        if plan.mode is TransferMode.C and int(plan.protocol_version) >= PROTOCOL_VERSION:
            expected_receiver_ranks = list(
                range(
                    settings.train_world_size,
                    settings.train_world_size + settings.rollout_world_size,
                )
            )
            validation = validate_rollout_reports(
                combined_reports,
                expected_ranks=expected_receiver_ranks,
                attempt_id=plan.attempt_id,
                target_version=plan.target_version,
                sync_mode=plan.sync_mode,
                require_rules_for_full=(plan.sync_mode is SyncMode.FULL),
                require_audit=plan.audit_round,
            )
            if not validation.ok:
                inference_failure = inference_failure or validation.error
                failed_ranks.update(validation.failed_ranks)
            if reported_receiver_failure:
                inference_failure = (
                    inference_failure
                    or "receiver report failure: " + "; ".join(reported_receiver_failure)
                )
            if failed_ranks:
                mapped = {
                    _engine_for_rank(engine_pairs, rank) for rank in failed_ranks
                }
                mapped.discard(None)
                if mapped:
                    failed_engines.update(int(e) for e in mapped)
                else:
                    failed_engines.update(range(settings.rollout_engine_count))

        if train_failure:
            return RoundOutcome(
                success=False,
                error=train_failure,
                failure_side="training",
                failed_engine_ids=tuple(sorted(failed_engines)),
                failed_receiver_ranks=tuple(sorted(failed_ranks)),
                stale_results=stale,
                timed_out=timed_out,
                train_pending=train_pending,
                rollout_pending=rollout_pending,
            )
        if inference_failure:
            if not failed_engines:
                failed_engines.update(range(settings.rollout_engine_count))
            return RoundOutcome(
                success=False,
                error=inference_failure,
                failure_side="inference",
                failed_engine_ids=tuple(sorted(failed_engines)),
                failed_receiver_ranks=tuple(sorted(failed_ranks)),
                stale_results=stale,
                timed_out=timed_out,
                train_pending=train_pending,
                rollout_pending=rollout_pending,
            )
        return RoundOutcome(
            success=True,
            failed_receiver_ranks=tuple(sorted(failed_ranks)),
            stale_results=stale,
            timed_out=timed_out,
            train_pending=train_pending,
            rollout_pending=rollout_pending,
        )

    def fail_round(self, plan: RoundPlan, outcome: RoundOutcome) -> RecoveryPlan:
        if outcome.success:
            raise ValueError("fail_round requires a failed outcome")
        if outcome.failure_side == "training":
            self._failed_stop_error = outcome.error or "training side failed"
            raise WeightSyncFailStop(self._failed_stop_error)
        if not self.settings.use_fault_tolerance:
            self._failed_stop_error = (
                f"inference failure with use_fault_tolerance=false: {outcome.error}"
            )
            raise WeightSyncFailStop(self._failed_stop_error)
        self._awaiting_recovery = True
        self._awaiting_audit = False
        self._pending_audit_plan = None
        self._recovery_target = plan.target_version
        self.table_epoch += 1
        self.group_epoch += 1
        self._last_round_all_committed = False
        self._last_committed_table_epoch = None
        self._recovery_count += 1
        killed = outcome.failed_engine_ids or tuple(
            range(self.settings.rollout_engine_count)
        )
        return RecoveryPlan(
            target_version=plan.target_version,
            table_epoch=self.table_epoch,
            group_epoch=self.group_epoch,
            recreate=True,
            force_full_reason=FullSendReason.RECOVERY_FULL,
            failed_engine_ids=tuple(sorted(killed)),
        )

    def abandon_recovery(self, error: str) -> None:
        self._failed_stop_error = str(error)
        self._awaiting_recovery = False

    def commit_round(
        self,
        plan: RoundPlan,
        commit_results: Sequence[FetchedResult],
    ) -> bool:
        """Advance committed_version after all training ranks confirm commit."""
        error = ""
        if plan.audit_round:
            error = "audit transfers must not be committed"
        elif len(commit_results) != self.settings.train_world_size:
            error = (
                f"expected {self.settings.train_world_size} commit confirmations, "
                f"got {len(commit_results)}"
            )
        for item in commit_results:
            if error:
                break
            if item.pending:
                error = f"commit rank {item.index} pending"
                break
            if item.error:
                error = f"commit rank {item.index} failed: {item.error}"
                break
            result = item.value
            if not isinstance(result, CommitConfirmation):
                raise TypeError(
                    f"commit result must be CommitConfirmation, got "
                    f"{type(result).__name__}"
                )
            if result.attempt_id != plan.attempt_id:
                error = (
                    f"commit rank {item.index} attempt {result.attempt_id} != "
                    f"{plan.attempt_id}"
                )
                break
            if result.target_version != plan.target_version:
                error = (
                    f"commit rank {item.index} target {result.target_version} != "
                    f"{plan.target_version}"
                )
                break
            if not result.success or not result.committed:
                error = (
                    f"commit rank {item.index} rejected: "
                    f"{result.error or 'not committed'}"
                )
                break
        if error:
            self._failed_stop_error = error
            raise WeightSyncFailStop(error)
        self.committed_version = plan.target_version
        self._last_committed_table_epoch = plan.table_epoch
        self._awaiting_recovery = False
        self._recovery_target = None
        if plan.audit_due_after:
            self._awaiting_audit = True
            self._pending_audit_plan = plan
            self._last_round_all_committed = True
        else:
            self._last_round_all_committed = True
        return True
