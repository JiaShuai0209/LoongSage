"""Controller-side metric merge for weight synchronization.

All values returned here are numeric so they can be passed to ``track()``.
The tracked set is a compact 11-metric ``weight_sync/`` namespace (times in
seconds, sizes in GB = 1e9 bytes).  Detailed per-round breakdowns (full-send
reasons, tensor counts, sub-segment timings, tracker hook time, memory peaks
and extra memory versus round start) go to the INFO log via
:func:`format_weight_sync_log`.

Timing attribution (default mode, no extra synchronize):
- sender segments (export / encode / transfer wait) are mutually exclusive
  host-time slices of the broadcast source's sync wall clock.  Because CUDA
  work is asynchronous, GPU work is charged to the next blocking point (e.g.
  Bridge export kernels or packed kernels can show up in transfer wait).
- receiver segments (wait / delta / raw tensor) are mutually exclusive host
  time slices; NCCL metadata broadcast host syncs can charge queued apply GPU
  work to wait, while asynchronous data receives charge transfer time to
  delta/raw.
Set ``WEIGHT_SYNC_PRECISE_TIMING=1`` to insert synchronizes at segment
boundaries: segments then reflect each phase's real GPU cost, at the price of
losing host/GPU overlap (total wall time grows).
"""

from __future__ import annotations

import json
from typing import Sequence

from coda.delta_sync.reports import EngineUpdateResult, WeightSyncReport

GB = 1_000_000_000.0


def _merge_reports(
    train_values: Sequence[WeightSyncReport],
    rollout_values: Sequence[EngineUpdateResult],
) -> tuple[list[WeightSyncReport], WeightSyncReport, list[EngineUpdateResult]]:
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
    return reports, sources[0], engine_values


def _receiver_max(source: WeightSyncReport, attr: str) -> float:
    reports = list(source.rollout_reports)
    if not reports:
        return 0.0
    return float(max(float(getattr(report, attr, 0.0)) for report in reports))


def merge_weight_sync_metrics(
    train_values: Sequence[WeightSyncReport],
    rollout_values: Sequence[EngineUpdateResult] = (),
    *,
    recovery_seconds: float = 0.0,
) -> dict[str, float]:
    """Merge training reports and engine results into ``weight_sync/`` metrics.

    Timing segments come from the broadcast-source sender (host-time,
    mutually exclusive) and take the max across inference ranks (host-time,
    mutually exclusive).  ``sent_GB`` is the sum of raw/pos/value bytes.
    """
    del recovery_seconds
    reports, source, _engine_values = _merge_reports(train_values, rollout_values)
    metrics: dict[str, float] = {}
    metrics["weight_sync/send_export_time_s"] = float(source.send_export_seconds)
    metrics["weight_sync/send_encode_time_s"] = float(source.send_encode_seconds)
    metrics["weight_sync/send_transfer_wait_time_s"] = float(
        source.send_transfer_wait_seconds
    )
    metrics["weight_sync/recv_wait_time_s"] = _receiver_max(source, "wait_seconds")
    metrics["weight_sync/recv_delta_time_s"] = _receiver_max(source, "delta_seconds")
    metrics["weight_sync/recv_raw_tensor_time_s"] = _receiver_max(
        source, "raw_tensor_seconds"
    )

    raw_bytes = float(int(source.full_bytes_sent))
    pos_bytes = float(int(source.delta_pos_bytes_sent))
    val_bytes = float(int(source.delta_val_bytes_sent))
    metrics["weight_sync/sent_GB"] = (raw_bytes + pos_bytes + val_bytes) / GB
    metrics["weight_sync/sent_raw_tensor_GB"] = raw_bytes / GB
    metrics["weight_sync/sent_delta_pos_GB"] = pos_bytes / GB
    metrics["weight_sync/sent_delta_val_GB"] = val_bytes / GB

    total_elements = int(source.total_elements)
    changed_count = int(source.changed_count)
    metrics["weight_sync/param_changed_ratio"] = (
        float(changed_count) / float(total_elements) if total_elements else 0.0
    )
    return metrics


def format_weight_sync_log(
    train_values: Sequence[WeightSyncReport],
    rollout_values: Sequence[EngineUpdateResult] = (),
    *,
    recovery_seconds: float = 0.0,
) -> str:
    """One-line per-round INFO log with the details dropped from mlflow."""
    reports, source, _engine_values = _merge_reports(train_values, rollout_values)
    reason_counts = dict(source.full_reason_counts)
    if source.full_send_reason is not None and not reason_counts:
        reason_counts[source.full_send_reason.name] = 1
    receiver_reports = list(source.rollout_reports)
    details = {
        "sync_mode": source.sync_mode.value,
        "round_force_reason": source.round_force_reason,
        "full_reason": reason_counts,
        "skip_tensors": int(source.planned_skip),
        "delta_tensors": int(source.planned_delta),
        "raw_tensors": int(source.planned_full),
        "segments": {
            key: round(float(value), 4)
            for key, value in sorted(source.segment_seconds.items())
        },
        "tracker_hook_s": round(
            float(source.segment_seconds.get("delta_hook", 0.0)), 4
        ),
        "train_peak_mem_GB": round(
            max((int(value.memory_peak_bytes) for value in reports), default=0) / GB, 3
        ),
        "rollout_peak_mem_GB": round(
            max(
                (int(report.peak_memory_bytes) for report in receiver_reports),
                default=0,
            )
            / GB,
            3,
        ),
        "recv_total_wait_s": round(_receiver_max(source, "wait_seconds"), 4),
        "recv_total_delta_s": round(_receiver_max(source, "delta_seconds"), 4),
        "recv_total_raw_s": round(_receiver_max(source, "raw_tensor_seconds"), 4),
        "recovery_s": round(float(recovery_seconds), 4),
        "train_sync_extra_mem_GB": round(
            max((int(value.extra_memory_bytes) for value in reports), default=0) / GB,
            3,
        ),
        "rollout_sync_extra_mem_GB": round(
            max(
                (int(report.extra_memory_bytes) for report in receiver_reports),
                default=0,
            )
            / GB,
            3,
        ),
        "sent_GB": round(
            (
                source.full_bytes_sent
                + source.delta_pos_bytes_sent
                + source.delta_val_bytes_sent
            )
            / GB,
            4,
        ),
        "metadata_bytes": int(source.metadata_bytes),
        "control_bytes": int(source.control_bytes),
        "frames": int(source.frames),
    }
    return json.dumps(details, sort_keys=True)
