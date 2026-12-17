"""Controller-side metric merge for weight synchronization (T8).

All values returned here are numeric so they can be passed to ``track()``.
Overlapping CUDA segments are reported individually (max across ranks for
rank-local segments); they are never summed.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from coda.delta_sync.types import FullSendReason


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _segments(obj: Any) -> dict[str, float]:
    raw = _get(obj, "segment_seconds", None) or {}
    result: dict[str, float] = {}
    for key, value in dict(raw).items():
        try:
            result[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return result


def _select_source(train_values: Sequence[Any]) -> Optional[Any]:
    best = None
    best_score = None
    for value in train_values:
        if value is None:
            continue
        reports = _get(value, "rollout_reports", None) or []
        segments = _segments(value)
        score = (
            len(reports) > 0,
            float(_get(value, "payload_bytes_sent", 0) or 0),
            float(_get(value, "control_bytes", 0) or 0),
            float(_get(value, "metadata_bytes", 0) or 0),
            float(_get(value, "frames", 0) or 0),
            max(segments.values(), default=0.0),
        )
        if best_score is None or score > best_score:
            best = value
            best_score = score
    return best


def _mode_value(value: Any) -> str:
    if isinstance(value, str):
        return value.lower().split(".")[-1]
    raw = getattr(value, "value", value)
    return str(raw).lower().split(".")[-1]


def _reason_name(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, FullSendReason):
        return value.name
    raw = getattr(value, "name", None)
    if raw is not None:
        return str(raw)
    return str(value).split(".")[-1]


def merge_weight_sync_metrics(
    train_values: Sequence[Any],
    rollout_values: Sequence[Any] = (),
    *,
    recovery_seconds: float = 0.0,
) -> dict[str, float]:
    """Merge all training-side reports and engine results into track() metrics.

    ``train_values`` contains every training rank's :class:`WeightSyncReport`
    (dict or object), so the broadcast source may differ from the training main
    rank.  ``rollout_values`` contains the engine results (for engine-level
    receive/apply wall time).
    """
    metrics: dict[str, float] = {}
    source = _select_source(train_values)
    if source is not None:
        sync_mode = _mode_value(_get(source, "sync_mode", "full"))
        metrics["delta/sync_mode"] = 1.0 if sync_mode == "delta" else 0.0
        metrics["delta/fallback_full"] = 0.0 if sync_mode == "delta" else 1.0
        reason_counts = dict(_get(source, "full_reason_counts", {}) or {})
        if _get(source, "full_send_reason", None) is not None and not reason_counts:
            name = _reason_name(_get(source, "full_send_reason"))
            if name:
                reason_counts[name] = 1
        total_reasons = 0
        for name, count in reason_counts.items():
            count_i = int(count)
            total_reasons += count_i
            metrics[f"delta/full_reason/{name}"] = float(count_i)
        metrics["delta/full_reason_count"] = float(total_reasons)

        total_elements = int(_get(source, "total_elements", 0) or 0)
        changed_count = int(_get(source, "changed_count", 0) or 0)
        metrics["delta/total_elements"] = float(total_elements)
        metrics["delta/changed_count"] = float(changed_count)
        metrics["delta/changed_ratio"] = (
            float(changed_count) / float(total_elements) if total_elements else 0.0
        )
        for label, stats in dict(_get(source, "group_stats", {}) or {}).items():
            group_total = int(stats.get("total_elements", 0) or 0)
            group_changed = int(stats.get("changed_count", 0) or 0)
            metrics[f"delta/changed_ratio/{label}"] = (
                float(group_changed) / float(group_total) if group_total else 0.0
            )
            metrics[f"delta/group/{label}/tensors"] = float(
                int(stats.get("tensors", 0) or 0)
            )

        metrics["delta/skip_tasks"] = float(int(_get(source, "planned_skip", 0) or 0))
        metrics["delta/delta_tasks"] = float(int(_get(source, "planned_delta", 0) or 0))
        metrics["delta/full_tasks"] = float(int(_get(source, "planned_full", 0) or 0))
        metrics["delta/payload_bytes"] = float(
            int(_get(source, "payload_bytes_sent", 0) or 0)
        )
        metrics["delta/full_bytes"] = float(
            int(_get(source, "full_bytes_sent", 0) or 0)
        )
        metrics["delta/delta_bytes"] = float(
            int(_get(source, "delta_bytes_sent", 0) or 0)
        )
        metrics["delta/metadata_bytes"] = float(
            int(_get(source, "metadata_bytes", 0) or 0)
        )
        metrics["delta/control_bytes"] = float(
            int(_get(source, "control_bytes", 0) or 0)
        )
        metrics["delta/frames"] = float(int(_get(source, "frames", 0) or 0))
        metrics["delta/bucket_only_bytes"] = float(
            sum(
                int(_get(value, "bucket_only_payload_bytes", 0) or 0)
                for value in train_values
                if value is not None
            )
        )

        receiver_reports = list(_get(source, "rollout_reports", None) or [])
        metrics["mem/delta_peak_rollout"] = float(
            max(
                (int(_get(report, "peak_memory_bytes", 0) or 0) for report in receiver_reports),
                default=0,
            )
        )
        audit_mismatches = 0
        audit_checked = 0
        for report in receiver_reports:
            audit = _get(report, "audit_result", None)
            if audit is not None:
                audit_checked += 1
                if not bool(_get(audit, "ok", False)):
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
    for value in train_values:
        if value is None:
            continue
        for key, seconds in _segments(value).items():
            segment_max[key] = max(segment_max.get(key, 0.0), float(seconds))
    for key, seconds in segment_max.items():
        metrics[f"timing/{key}"] = float(seconds)
    metrics["timing/sync_recovery"] = float(recovery_seconds)

    metrics["mem/delta_peak_train"] = float(
        max(
            (int(_get(value, "memory_peak_bytes", 0) or 0) for value in train_values if value is not None),
            default=0,
        )
    )
    metrics.setdefault("mem/delta_peak_rollout", 0.0)

    recv_seconds = 0.0
    for value in rollout_values:
        if value is None:
            continue
        raw = _get(value, "recv_apply_seconds", None)
        if raw is not None:
            recv_seconds = max(recv_seconds, float(raw))
    metrics["timing/sync_recv_apply"] = float(recv_seconds)
    return metrics
