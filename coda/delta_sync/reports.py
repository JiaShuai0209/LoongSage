"""Central dataclass report types for delta weight synchronization.

Training-side results use :class:`WeightSyncReport`, inference/rollout ranks
use :class:`RolloutRankReport`, engine actors return
:class:`EngineUpdateResult`, and commit confirmations use
:class:`CommitConfirmation`.  All of them are plain dataclasses so Ray/Gloo
pickle them without dict/object compatibility branches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional, Sequence

if TYPE_CHECKING:
    from coda.delta_sync.receiver_rules import ReceiverRules

from coda.delta_sync.types import FullSendReason
from coda.transfer_mesh.protocol import SyncMode, TransferMode


@dataclass(frozen=True)
class ReportAuditMismatch:
    name: str
    byte_offset: int
    expected_byte: int
    actual_byte: int


@dataclass(frozen=True)
class ReportAuditResult:
    ok: bool
    mismatch: Optional[ReportAuditMismatch] = None
    checked_tensors: int = 0
    checked_bytes: int = 0


@dataclass(frozen=True)
class RolloutDirectStats:
    direct_ops: int = 0
    direct_elements: int = 0
    loader_tensors: int = 0
    skipped_tensors: int = 0
    post_load_weights_calls: int = 0
    recording_targets: int = 0
    static_excluded: int = 0


@dataclass
class RolloutRankReport:
    """Per inference-rank report exchanged on the channel Gloo group (C1)."""

    rank: int
    attempt_id: int
    target_version: int
    success: bool = True
    error: str = ""
    sync_mode: SyncMode = SyncMode.FULL
    receiver_rules: Optional["ReceiverRules"] = None
    direct_stats: RolloutDirectStats = field(default_factory=RolloutDirectStats)
    peak_memory_bytes: int = 0
    audit_result: Optional[ReportAuditResult] = None


@dataclass
class WeightSyncReport:
    """Structured result of one training-side weight sync round."""

    rank: int = 0
    is_broadcast_source: bool = False
    attempt_id: int = 0
    base_version: int = 0
    target_version: int = 0
    table_epoch: int = 0
    group_epoch: int = 0
    mode: TransferMode = TransferMode.A
    sync_mode: SyncMode = SyncMode.FULL
    protocol_version: int = 1
    audit_round: bool = False
    train_success: bool = True
    success: bool = True
    error: str = ""
    receiver_failure: str = ""
    receiver_failed_ranks: tuple[int, ...] = ()
    full_send_reason: Optional[FullSendReason] = None
    full_reason_counts: dict[str, int] = field(default_factory=dict)
    planned_skip: int = 0
    planned_delta: int = 0
    planned_full: int = 0
    changed_count: int = 0
    total_elements: int = 0
    group_stats: dict[str, dict[str, int]] = field(default_factory=dict)
    payload_bytes_sent: int = 0
    bucket_only_payload_bytes: int = 0
    full_bytes_sent: int = 0
    delta_bytes_sent: int = 0
    metadata_bytes: int = 0
    control_bytes: int = 0
    frames: int = 0
    segment_seconds: dict[str, float] = field(default_factory=dict)
    memory_peak_bytes: int = 0
    rollout_reports: list[RolloutRankReport] = field(default_factory=list)
    receiver_rules_digest: str = ""


@dataclass
class EngineUpdateResult:
    """Engine-side result of one update_weights_from_channel request."""

    engine_id: int
    rank_base: int
    attempt_id: int
    target_version: int
    weight_version: str = ""
    update_success: bool = False
    end_success: bool = False
    success: bool = False
    update_message: str = ""
    end_message: str = ""
    message: str = ""
    recv_apply_seconds: float = 0.0


@dataclass
class CommitConfirmation:
    rank: int
    attempt_id: int
    target_version: int
    success: bool
    committed: bool = True
    error: str = ""


@dataclass(frozen=True)
class WeightSyncCapability:
    mode: TransferMode
    full_send_reason: Optional[FullSendReason] = None
    detail: str = ""


@dataclass(frozen=True)
class RolloutReportValidation:
    error: str = ""
    failed_ranks: tuple[int, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.error


def validate_rollout_reports(
    reports: Sequence[RolloutRankReport],
    *,
    expected_ranks: Sequence[int],
    attempt_id: int,
    target_version: int,
    sync_mode: SyncMode,
    require_rules_for_full: bool = True,
    require_audit: bool = False,
) -> RolloutReportValidation:
    """Validate collected rollout reports; collect failed ranks for recovery."""
    expected = sorted(int(rank) for rank in expected_ranks)
    expected_set = set(expected)
    failed: set[int] = set()
    seen: dict[int, RolloutRankReport] = {}
    errors: list[str] = []
    if not expected:
        return RolloutReportValidation()
    if not reports:
        return RolloutReportValidation(
            error="missing rollout reports", failed_ranks=tuple(expected)
        )
    for report in reports:
        if not isinstance(report, RolloutRankReport):
            raise TypeError(
                f"expected RolloutRankReport, got {type(report).__name__}"
            )
        if report.rank in seen:
            errors.append(f"duplicate rollout report rank {report.rank}")
            failed.add(report.rank)
            continue
        seen[report.rank] = report
    missing = sorted(expected_set - set(seen))
    extra = sorted(set(seen) - expected_set)
    if missing or extra:
        errors.append(
            f"rollout report ranks mismatch: missing={missing} extra={extra}"
        )
        failed.update(missing)
        failed.update(extra)
    for rank in expected:
        report = seen.get(rank)
        if report is None:
            continue
        rank_error = ""
        if not report.success:
            rank_error = f"rollout rank {rank} reported failure: {report.error}"
        elif report.error:
            rank_error = f"rollout rank {rank} reported error: {report.error}"
        elif report.attempt_id != int(attempt_id):
            rank_error = (
                f"rollout rank {rank} report attempt {report.attempt_id} != "
                f"{attempt_id}"
            )
        elif report.target_version != int(target_version):
            rank_error = (
                f"rollout rank {rank} report target {report.target_version} != "
                f"{target_version}"
            )
        elif report.sync_mode is not sync_mode:
            rank_error = (
                f"rollout rank {rank} report sync_mode {report.sync_mode.value} != "
                f"{sync_mode.value}"
            )
        elif sync_mode is SyncMode.FULL and require_rules_for_full and report.receiver_rules is None:
            rank_error = f"rollout rank {rank} full report missing receiver_rules"
        elif report.audit_result is not None and not report.audit_result.ok:
            rank_error = f"rollout rank {rank} audit mismatch"
        elif require_audit and report.audit_result is None:
            rank_error = f"rollout rank {rank} missing audit result"
        if rank_error:
            errors.append(rank_error)
            failed.add(rank)
    return RolloutReportValidation(
        error="; ".join(errors), failed_ranks=tuple(sorted(failed))
    )
