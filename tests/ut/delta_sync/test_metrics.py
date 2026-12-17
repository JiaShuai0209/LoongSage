"""T8 metric merge tests (Controller-side, model-agnostic labels)."""

from __future__ import annotations

from coda.delta_sync.integration import WeightSyncReport
from coda.delta_sync.metrics import merge_weight_sync_metrics
from coda.delta_sync.types import FullSendReason
from coda.transfer_mesh.protocol import SyncMode


def _report(**overrides):
    base = dict(
        rank=0,
        attempt_id=3,
        base_version=2,
        target_version=3,
        mode="C",
        sync_mode=SyncMode.DELTA,
        protocol_version=2,
        success=True,
    )
    base.update(overrides)
    return WeightSyncReport(**base)


def test_merged_metrics_fields_and_group_labels_are_model_agnostic():
    receiver_report = {
        "rank": 2,
        "attempt_id": 3,
        "target_version": 3,
        "success": True,
        "sync_mode": "delta",
        "receiver_rules": None,
        "direct_stats": {},
        "peak_memory_bytes": 2048,
        "audit_result": {"ok": True, "mismatch": None},
    }
    source = _report(
        rank=0,
        planned_skip=3,
        planned_delta=2,
        planned_full=1,
        changed_count=5,
        total_elements=100,
        group_stats={
            "ColumnParallelMapping": {
                "tensors": 2,
                "skip_tensors": 0,
                "delta_tensors": 2,
                "full_tensors": 0,
                "total_elements": 60,
                "changed_count": 5,
            },
            "GatedMLPMapping": {
                "tensors": 4,
                "skip_tensors": 3,
                "delta_tensors": 0,
                "full_tensors": 1,
                "total_elements": 40,
                "changed_count": 0,
            },
        },
        full_reason_counts={"RECEIVER_NON_DIRECT": 1},
        payload_bytes_sent=1234,
        full_bytes_sent=500,
        delta_bytes_sent=700,
        metadata_bytes=30,
        control_bytes=40,
        frames=3,
        bucket_only_payload_bytes=0,
        segment_seconds={
            "delta_hook": 0.01,
            "delta_gather": 0.02,
            "delta_reorder": 0.03,
            "delta_pack": 0.04,
            "sync_send": 0.5,
        },
        memory_peak_bytes=4096,
        rollout_reports=[receiver_report],
    )
    # Main rank (rank 1) is NOT the broadcast source: it has no bytes/reports.
    non_source = _report(
        rank=1,
        planned_skip=3,
        planned_delta=2,
        planned_full=1,
        changed_count=5,
        total_elements=100,
        segment_seconds={"sync_send": 0.9, "delta_hook": 0.08},
        memory_peak_bytes=8192,
        bucket_only_payload_bytes=111,
    )
    rollout_results = [
        {"engine_id": 0, "success": True, "recv_apply_seconds": 0.6},
        {"engine_id": 1, "success": True, "recv_apply_seconds": 1.1},
    ]
    metrics = merge_weight_sync_metrics(
        [non_source, source], rollout_results, recovery_seconds=0.25
    )
    required = {
        "delta/sync_mode",
        "delta/fallback_full",
        "delta/changed_ratio",
        "delta/changed_ratio/ColumnParallelMapping",
        "delta/changed_ratio/GatedMLPMapping",
        "delta/changed_count",
        "delta/total_elements",
        "delta/payload_bytes",
        "delta/full_bytes",
        "delta/delta_bytes",
        "delta/metadata_bytes",
        "delta/control_bytes",
        "delta/frames",
        "delta/bucket_only_bytes",
        "delta/skip_tasks",
        "delta/delta_tasks",
        "delta/full_tasks",
        "delta/full_reason/RECEIVER_NON_DIRECT",
        "timing/delta_hook",
        "timing/delta_gather",
        "timing/delta_reorder",
        "timing/delta_pack",
        "timing/sync_send",
        "timing/sync_recv_apply",
        "timing/sync_recovery",
        "mem/delta_peak_train",
        "mem/delta_peak_rollout",
        "delta/audit_mismatch",
    }
    assert required <= set(metrics)
    assert metrics["delta/sync_mode"] == 1.0
    assert metrics["delta/changed_ratio"] == 0.05
    assert metrics["delta/changed_ratio/ColumnParallelMapping"] == 5 / 60
    assert metrics["delta/changed_ratio/GatedMLPMapping"] == 0.0
    assert metrics["delta/payload_bytes"] == 1234.0  # taken from source rank, not main
    assert metrics["delta/full_bytes"] == 500.0
    assert metrics["delta/delta_bytes"] == 700.0
    assert metrics["delta/metadata_bytes"] == 30.0
    assert metrics["delta/control_bytes"] == 40.0
    assert metrics["delta/skip_tasks"] == 3.0
    assert metrics["delta/delta_tasks"] == 2.0
    assert metrics["delta/full_tasks"] == 1.0
    assert metrics["delta/bucket_only_bytes"] == 111.0
    # overlapping segments are maxed, never summed
    assert metrics["timing/sync_send"] == 0.9
    assert metrics["timing/delta_hook"] == 0.08
    assert metrics["timing/sync_recv_apply"] == 1.1
    assert metrics["timing/sync_recovery"] == 0.25
    assert metrics["mem/delta_peak_train"] == 8192.0
    assert metrics["mem/delta_peak_rollout"] == 2048.0
    assert metrics["delta/audit_mismatch"] == 0.0


def test_skip_only_round_payload_zero_but_metadata_counted():
    receiver_report = {
        "rank": 2,
        "attempt_id": 4,
        "target_version": 4,
        "success": True,
        "sync_mode": "delta",
        "receiver_rules": None,
        "direct_stats": {},
        "peak_memory_bytes": 0,
        "audit_result": None,
    }
    source = _report(
        rank=0,
        attempt_id=4,
        target_version=4,
        planned_skip=6,
        planned_delta=0,
        planned_full=0,
        payload_bytes_sent=0,
        full_bytes_sent=0,
        delta_bytes_sent=0,
        metadata_bytes=1,
        control_bytes=60,
        frames=1,
        rollout_reports=[receiver_report],
        sync_mode=SyncMode.DELTA,
    )
    metrics = merge_weight_sync_metrics([source], [{"recv_apply_seconds": 0.2}])
    assert metrics["delta/payload_bytes"] == 0.0
    assert metrics["delta/full_bytes"] == 0.0
    assert metrics["delta/delta_bytes"] == 0.0
    assert metrics["delta/metadata_bytes"] > 0.0
    assert metrics["delta/control_bytes"] > 0.0
    assert metrics["delta/frames"] == 1.0
    assert metrics["delta/skip_tasks"] == 6.0
    assert metrics["delta/delta_tasks"] == 0.0
    assert metrics["delta/full_tasks"] == 0.0


def test_full_round_reason_and_audit_mismatch_reported():
    receiver_report = {
        "rank": 2,
        "attempt_id": 1,
        "target_version": 1,
        "success": True,
        "sync_mode": "full",
        "receiver_rules": {"manifest_digest": "d"},
        "peak_memory_bytes": 10,
        "audit_result": {
            "ok": False,
            "mismatch": {
                "name": "col.weight",
                "byte_offset": 4,
                "expected_byte": 1,
                "actual_byte": 2,
            },
        },
    }
    source = _report(
        rank=0,
        attempt_id=1,
        target_version=1,
        sync_mode=SyncMode.FULL,
        planned_skip=0,
        planned_delta=0,
        planned_full=6,
        full_send_reason=FullSendReason.MANDATORY_RELOAD,
        payload_bytes_sent=100,
        rollout_reports=[receiver_report],
    )
    metrics = merge_weight_sync_metrics([source], [])
    assert metrics["delta/sync_mode"] == 0.0
    assert metrics["delta/fallback_full"] == 1.0
    assert metrics["delta/full_reason/MANDATORY_RELOAD"] == 1.0
    assert metrics["delta/audit_mismatch"] == 1.0
    assert metrics["delta/audit_checked"] == 1.0
