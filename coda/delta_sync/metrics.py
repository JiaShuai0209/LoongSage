"""Controller-side metric merge for weight synchronization (T8).

All values returned here are numeric so they can be passed to ``track()``.
Training reports are exclusively :class:`WeightSyncReport`; engine results
are :class:`EngineUpdateResult`.  Overlapping CUDA segments are reported
individually (max across ranks), never summed.
"""

from __future__ import annotations

from typing import Optional, Sequence

from coda.delta_sync.reports import EngineUpdateResult, WeightSyncReport
from coda.delta_sync.types import FullSendReason
from coda.transfer_mesh.protocol import SyncMode


def merge_weight_sync_metrics(
    train_values: Sequence[WeightSyncReport],
    rollout_values: Sequence[EngineUpdateResult] = (),
    *,
    recovery_seconds: float = 0.0,
) -> dict[str, float]:
    """Merge all training-side reports and engine results into track() metrics.

    Exactly one training report must have ``is_broadcast_source=True``; its
    byte counters and receiver reports are used.  Rank-local memory and timing
    values take MAX across all training reports.
    """
    reports = [value for value in train_values if value is not None]
    for value in reports:
        if not isinstance(value, WeightSyncReport):
            raise TypeError(
                f"train_values must be WeightSyncReport, got {type(value).__name__}"
            )
    engine_values = [value for value in rollout_values if value is not None]
    for value in engine_values:
        if not isinstance(value, EngineUpdateResult):
            raise TypeError(
                f"rollout_values must be EngineUpdateResult, got {type(value).__name__}"
            )
    sources = [value for value in reports if value.is_broadcast_source]
    if len(sources) != 1:
        raise ValueError(
            f"expected exactly one broadcast-source training report, got {len(sources)}"
        )
    source = sources[0]
    metrics: dict[str, float] = {}
    metrics["delta/sync_mode"] = 1.0 if source.sync_mode is SyncMode.DELTA else 0.0
    metrics["delta/fallback_full"] = 0.0 if source.sync_mode is SyncMode.DELTA else 1.0
    reason_counts = dict(source.full_reason_counts)
    if source.full_send_reason is not None and not reason_counts:
        reason_counts[source.full_send_reason.name] = 1
    total_reasons = 0
    for name, count in reason_counts.items():
        count_i = int(count)
        total_reasons += count_i
        metrics[f"delta/full_reason/{name}"] = float(count_i)
    metrics["delta/full_reason_count"] = float(total_reasons)

    total_elements = int(source.total_elements)
    changed_count = int(source.changed_count)
    metrics["delta/total_elements"] = float(total_elements)
    metrics["delta/changed_count"] = float(changed_count)
    metrics["delta/changed_ratio"] = (
        float(changed_count) / float(total_elements) if total_elements else 0.0
    )
    for label, stats in source.group_stats.items():
        group_total = int(stats.get("total_elements", 0))
        group_changed = int(stats.get("changed_count", 0))
        metrics[f"delta/changed_ratio/{label}"] = (
            float(group_changed) / float(group_total) if group_total else 0.0
        )
        metrics[f"delta/group/{label}/tensors"] = float(int(stats.get("tensors", 0)))

    metrics["delta/skip_tasks"] = float(source.planned_skip)
    metrics["delta/delta_tasks"] = float(source.planned_delta)
    metrics["delta/full_tasks"] = float(source.planned_full)
    metrics["delta/payload_bytes"] = float(source.payload_bytes_sent)
    metrics["delta/full_bytes"] = float(source.full_bytes_sent)
    metrics["delta/delta_bytes"] = float(source.delta_bytes_sent)
    metrics["delta/metadata_bytes"] = float(source.metadata_bytes)
    metrics["delta/control_bytes"] = float(source.control_bytes)
    metrics["delta/frames"] = float(source.frames)
    metrics["delta/bucket_only_bytes"] = float(
        sum(value.bucket_only_payload_bytes for value in reports)
    )

    receiver_reports = list(source.rollout_reports)
    metrics["mem/delta_peak_rollout"] = float(
        max((int(report.peak_memory_bytes) for report in receiver_reports), default=0)
    )
    audit_mismatches = 0
    audit_checked = 0
    for report in receiver_reports:
        if report.audit_result is not None:
            audit_checked += 1
            if not report.audit_result.ok:
                audit_mismatches += 1
    metrics["delta/audit_mismatch"] = float(audit_mismatches)
    metrics["delta/audit_checked"] = float(audit_checked)

    segment_max: dict[str, float] = {
        "delta_hook": 0.0,
        "delta_gather": 0.0,
        "delta_reorder": 0.0,
        "delta_pack": 0.0,
        "sync_send": 0.0,
    }
    for value in reports:
        for key, seconds in value.segment_seconds.items():
            segment_max[key] = max(segment_max.get(key, 0.0), float(seconds))
    for key, seconds in segment_max.items():
        metrics[f"timing/{key}"] = float(seconds)
    metrics["timing/sync_recovery"] = float(recovery_seconds)
    metrics["mem/delta_peak_train"] = float(
        max((int(value.memory_peak_bytes) for value in reports), default=0)
    )
    metrics["timing/sync_recv_apply"] = float(
        max((float(value.recv_apply_seconds) for value in engine_values), default=0.0)
    )
    return metrics
