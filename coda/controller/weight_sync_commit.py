"""Pure commit / recovery state machine for weight synchronization (T7b).

No ray or omegaconf imports: the Controller injects the wait and get
functions, which keeps the state machine unit-testable without those packages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Optional, Sequence


class WeightSyncFailStop(RuntimeError):
    """Unrecoverable weight-sync failure: the service must stop."""


class SyncPhase(str, Enum):
    READY = "ready"
    RECOVERING = "recovering"
    FAILED = "failed"


@dataclass(frozen=True)
class WeightSyncSettings:
    train_world_size: int
    rollout_world_size: int
    rollout_engine_count: int
    mode: str = "A"
    delta_enabled: bool = False
    protocol_version: int = 1
    timeout_seconds: float = 600.0
    audit_freq: int = 0
    use_fault_tolerance: bool = False
    dense_fallback_byte_ratio: float = 0.8

    @property
    def delta_capable(self) -> bool:
        return (
            str(self.mode).upper() == "C"
            and self.delta_enabled
            and int(self.protocol_version) >= 2
        )


@dataclass(frozen=True)
class RoundPlan:
    attempt_id: int
    target_version: int
    base_version: int
    table_epoch: int
    group_epoch: int
    mode: str
    delta_enabled: bool
    protocol_version: int
    sync_mode: str
    recreate: bool
    audit_round: bool
    receiver_rules: Optional[dict]
    receiver_rules_digest: str
    force_full_reason: Optional[str]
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
    failure_side: str = ""  # "", "training", "inference", "commit"
    failed_engine_ids: tuple[int, ...] = ()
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
    force_full_reason: str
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
    """Collect tagged asynchronous results with one timeout-bounded wait.

    ``wait_fn(refs, timeout)`` returns ``(ready_refs, pending_refs)`` like
    ``ray.wait(..., num_returns=len(refs), timeout=...)``.  ``get_fn([ref])``
    returns a one-element list (or raises), so one failing rank does not hide
    the other results.
    """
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
    except Exception as exc:  # noqa: BLE001 - treat wait failure as timeout
        for tag, group_refs in groups:
            results[tag] = [
                FetchedResult(tag=tag, index=index, error=f"wait failed: {exc}", pending=True)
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
            results[tag][index] = FetchedResult(
                tag=tag, index=index, pending=True
            )
            continue
        try:
            values = get_fn([ref])
            value = list(values)[0]
            if isinstance(value, BaseException):
                raise value
            results[tag][index] = FetchedResult(tag=tag, index=index, value=value)
        except Exception as exc:  # noqa: BLE001 - surfaced to evaluation
            results[tag][index] = FetchedResult(
                tag=tag, index=index, error=f"{type(exc).__name__}: {exc}"
            )
    timed_out = bool(pending)
    return results, timed_out


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _result_success(result: Any) -> bool:
    if isinstance(result, bool):
        return result
    return bool(_get(result, "success", False))


def _result_error(result: Any) -> str:
    message = _get(result, "error", "") or _get(result, "message", "") or ""
    return str(message)


def _result_attempt(result: Any) -> Optional[int]:
    value = _get(result, "attempt_id", None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _result_target(result: Any) -> Optional[int]:
    value = _get(result, "target_version", None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _rules_digest(rules: Optional[Mapping[str, Any]]) -> str:
    if not rules:
        return ""
    from coda.delta_sync.receiver_rules import ReceiverRules, receiver_rules_digest

    if isinstance(rules, ReceiverRules):
        return receiver_rules_digest(rules)
    return receiver_rules_digest(ReceiverRules.from_dict(dict(rules)))


def _report_ranks_engine_map(
    rollout_results: Sequence[Any], train_world_size: int
) -> list[tuple[int, int]]:
    """Return (global receiver rank base, engine_id) pairs sorted by base.

    Receiver channel ranks start after the training ranks (``train_world_size``
    plus the engine-local ``rank_base``).
    """
    pairs = []
    for result in rollout_results:
        engine_id = _get(result, "engine_id", None)
        rank_base = _get(result, "rank_base", None)
        if engine_id is None or rank_base is None:
            continue
        pairs.append((int(train_world_size) + int(rank_base), int(engine_id)))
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

    # ------------------------------------------------------------------ state
    @property
    def awaiting_recovery(self) -> bool:
        return self._awaiting_recovery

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
        return self._failed_stop_error is None and not self._awaiting_recovery

    def allow_training(self) -> bool:
        return self.allow_sampling()

    @property
    def recovery_count(self) -> int:
        return self._recovery_count

    # ---------------------------------------------------------------- planning
    def _next_recreate(self, *, new_engines: bool, recovery: bool) -> bool:
        return bool(new_engines or recovery)

    def begin_round(
        self,
        target_version: Optional[int] = None,
        *,
        new_engines: bool = False,
        receiver_rules: Optional[dict] = None,
        audit_round: Optional[bool] = None,
    ) -> RoundPlan:
        if self._failed_stop_error is not None:
            raise WeightSyncFailStop(self._failed_stop_error)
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

        if audit_round is None:
            audit_round = (
                self.settings.audit_freq > 0
                and self.round_number % self.settings.audit_freq == 0
            )
        audit = bool(audit_round) and not is_recovery

        recreate = self._next_recreate(new_engines=new_engines, recovery=is_recovery)
        if recreate and not is_recovery:
            self.group_epoch += 1

        force_reason: Optional[str] = None
        if is_recovery:
            force_reason = "RECOVERY_FULL"
        elif not self.settings.delta_capable:
            force_reason = "DELTA_DISABLED"
        elif new_engines:
            force_reason = "MANDATORY_RELOAD"
        elif rules_changed:
            force_reason = "RECEIVER_RULES_CHANGED"
        elif audit:
            force_reason = "AUDIT_ROUND"
        elif (
            not self._last_round_all_committed
            or self._last_committed_table_epoch != self.table_epoch
        ):
            force_reason = "MANDATORY_RELOAD"

        if self.settings.delta_capable and force_reason is None:
            sync_mode = "delta"
        else:
            sync_mode = "full"
            if force_reason is None:
                force_reason = "DELTA_DISABLED"
        if not self.settings.delta_capable:
            sync_mode = "full"

        return RoundPlan(
            attempt_id=attempt,
            target_version=target,
            base_version=base,
            table_epoch=self.table_epoch,
            group_epoch=self.group_epoch,
            mode=str(self.settings.mode).upper(),
            delta_enabled=bool(self.settings.delta_enabled),
            protocol_version=int(self.settings.protocol_version),
            sync_mode=sync_mode,
            recreate=recreate,
            audit_round=audit,
            receiver_rules=self._receiver_rules,
            receiver_rules_digest=self._rule_digest,
            force_full_reason=force_reason,
            round_number=self.round_number,
            is_recovery=is_recovery,
            new_engines=bool(new_engines),
        )

    # -------------------------------------------------------------- evaluation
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
        engine_pairs = _report_ranks_engine_map(
            [
                item.value
                for item in rollout_results
                if item.value is not None and not item.pending
            ],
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

        combined_reports: list[Any] = []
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
            attempt = _result_attempt(result)
            if attempt is not None and attempt != plan.attempt_id:
                stale += 1
                train_failure = train_failure or (
                    f"stale training attempt {attempt} != {plan.attempt_id}"
                )
                continue
            if not _result_success(result):
                train_failure = train_failure or (
                    f"training rank {item.index} reported failure: "
                    f"{_result_error(result)}"
                )
                continue
            target = _result_target(result)
            if target is not None and target != plan.target_version:
                train_failure = train_failure or (
                    f"training rank {item.index} target {target} != "
                    f"{plan.target_version}"
                )
            reports = _get(result, "rollout_reports", None)
            if reports:
                combined_reports.extend(reports)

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
            engine_id = _get(result, "engine_id", item.index)
            if engine_id is None:
                engine_id = item.index
            attempt = _result_attempt(result)
            if attempt is not None and attempt != plan.attempt_id:
                stale += 1
                inference_failure = inference_failure or (
                    f"stale rollout attempt {attempt} != {plan.attempt_id}"
                )
                failed_engines.add(int(engine_id))
                continue
            if not _result_success(result):
                inference_failure = inference_failure or (
                    f"rollout engine {engine_id} failed: "
                    f"{_result_error(result) or _result_error(item.value)}"
                )
                failed_engines.add(int(engine_id))
                continue
            update_ok = _get(result, "update_success", True)
            end_ok = _get(result, "end_success", True)
            if not bool(update_ok) or not bool(end_ok):
                inference_failure = inference_failure or (
                    f"rollout engine {engine_id} http update={bool(update_ok)} "
                    f"end={bool(end_ok)}"
                )
                failed_engines.add(int(engine_id))
                continue

        if plan.mode.upper() == "C" and settings.protocol_version >= 2:
            expected_receiver_ranks = range(
                settings.train_world_size,
                settings.train_world_size + settings.rollout_world_size,
            )
            from coda.delta_sync.integration import validate_rollout_reports

            error = validate_rollout_reports(
                combined_reports,
                expected_ranks=expected_receiver_ranks,
                attempt_id=plan.attempt_id,
                target_version=plan.target_version,
                sync_mode=plan.sync_mode,
                require_rules_for_full=(plan.sync_mode == "full"),
            )
            if error is not None:
                inference_failure = inference_failure or error
                bad_ranks = {
                    int(_get(report, "rank", -1))
                    for report in combined_reports
                    if not bool(_get(report, "success", False))
                    or str(_get(report, "error", ""))
                    or _result_attempt(report) != plan.attempt_id
                    or _result_target(report) != plan.target_version
                }
                mapped = {
                    _engine_for_rank(engine_pairs, rank) for rank in bad_ranks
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
                stale_results=stale,
                timed_out=timed_out,
                train_pending=train_pending,
                rollout_pending=rollout_pending,
            )
        return RoundOutcome(
            success=True,
            stale_results=stale,
            timed_out=timed_out,
            train_pending=train_pending,
            rollout_pending=rollout_pending,
        )

    # ---------------------------------------------------------------- recovery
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
            force_full_reason="RECOVERY_FULL",
            failed_engine_ids=tuple(sorted(killed)),
        )

    def abandon_recovery(self, error: str) -> None:
        self._failed_stop_error = str(error)
        self._awaiting_recovery = False

    # ------------------------------------------------------------------ commit
    def commit_round(
        self,
        plan: RoundPlan,
        commit_results: Sequence[FetchedResult],
    ) -> bool:
        """Advance committed_version after all training ranks confirm commit."""
        error = ""
        if len(commit_results) != self.settings.train_world_size:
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
            if _result_attempt(result) != plan.attempt_id:
                error = (
                    f"commit rank {item.index} attempt {_result_attempt(result)} "
                    f"!= {plan.attempt_id}"
                )
                break
            if _result_target(result) != plan.target_version:
                error = (
                    f"commit rank {item.index} target {_result_target(result)} "
                    f"!= {plan.target_version}"
                )
                break
            if not _result_success(result) or not bool(
                _get(result, "committed", True)
            ):
                error = (
                    f"commit rank {item.index} rejected: "
                    f"{_result_error(result) or 'not committed'}"
                )
                break
        if error:
            self._failed_stop_error = error
            raise WeightSyncFailStop(error)
        self.committed_version = plan.target_version
        self._last_round_all_committed = True
        self._last_committed_table_epoch = plan.table_epoch
        self._awaiting_recovery = False
        self._recovery_target = None
        return True
