"""T8 metric merge tests (dataclass reports, explicit broadcast source)."""

from __future__ import annotations

import pytest

from coda.delta_sync.receiver_rules import ReceiverRules
from coda.delta_sync.reports import (
    EngineUpdateResult,
    RolloutRankReport,
    WeightSyncReport,
)
from coda.delta_sync.metrics import merge_weight_sync_metrics
from coda.delta_sync.types import FullSendReason
from coda.transfer_mesh.protocol import SyncMode


def _report(**overrides):
    base = dict(
        rank=0,
        is_broadcast_source=True,
        attempt_id=3,
        base_version=2,
        target_version=3,
        mode="C",
        sync_mode=SyncMode.DELTA,
        protocol_version=3,
        train_success=True,
        success=True,
    )
    base.update(overrides)
    return WeightSyncReport(**base)


def _receiver(rank=2, **overrides):
    base = dict(
        rank=rank,
        attempt_id=3,
        target_version=3,
        success=True,
        sync_mode=SyncMode.DELTA,
        receiver_rules=None,
        peak_memory_bytes=2048,
    )
    base.update(overrides)
    return RolloutRankReport(**base)


def test_merged_metrics_uses_explicit_source_and_dataclass_reports():
    rules = ReceiverRules(manifest_digest="d")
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
        full_send_reason=FullSendReason.RECEIVER_NON_DIRECT,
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
        rollout_reports=[_receiver(2, receiver_rules=rules)],
    )
    non_source = _report(
        rank=1,
        is_broadcast_source=False,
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
        EngineUpdateResult(
            engine_id=0,
            rank_base=0,
            attempt_id=3,
            target_version=3,
            success=True,
            update_success=True,
            end_success=True,
            recv_apply_seconds=0.6,
        ),
        EngineUpdateResult(
            engine_id=1,
            rank_base=2,
            attempt_id=3,
            target_version=3,
            success=True,
            update_success=True,
            end_success=True,
            recv_apply_seconds=1.1,
        ),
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
    }
    assert required <= set(metrics)
    assert metrics["delta/sync_mode"] == 1.0
    assert metrics["delta/changed_ratio"] == 0.05
    assert metrics["delta/changed_ratio/ColumnParallelMapping"] == 5 / 60
    assert metrics["delta/changed_ratio/GatedMLPMapping"] == 0.0
    assert metrics["delta/payload_bytes"] == 1234.0
    assert metrics["delta/full_bytes"] == 500.0
    assert metrics["delta/delta_bytes"] == 700.0
    assert metrics["delta/metadata_bytes"] == 30.0
    assert metrics["delta/control_bytes"] == 40.0
    assert metrics["delta/skip_tasks"] == 3.0
    assert metrics["delta/delta_tasks"] == 2.0
    assert metrics["delta/full_tasks"] == 1.0
    assert metrics["delta/bucket_only_bytes"] == 111.0
    assert metrics["timing/sync_send"] == 0.9
    assert metrics["timing/delta_hook"] == 0.08
    assert metrics["timing/sync_recv_apply"] == 1.1
    assert metrics["timing/sync_recovery"] == 0.25
    assert metrics["mem/delta_peak_train"] == 8192.0
    assert metrics["mem/delta_peak_rollout"] == 2048.0


def test_metrics_require_exactly_one_broadcast_source():
    a = _report(rank=0, is_broadcast_source=False)
    b = _report(rank=1, is_broadcast_source=False)
    with pytest.raises(ValueError, match="exactly one"):
        merge_weight_sync_metrics([a, b])
    c = _report(rank=1, is_broadcast_source=True)
    with pytest.raises(ValueError, match="exactly one"):
        merge_weight_sync_metrics([_report(rank=0, is_broadcast_source=True), c])
    metrics = merge_weight_sync_metrics([a, c])
    assert "delta/payload_bytes" in metrics


def test_skip_only_round_payload_zero_but_metadata_counted():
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
        rollout_reports=[
            _receiver(
                attempt_id=4,
                target_version=4,
                sync_mode=SyncMode.DELTA,
                peak_memory_bytes=0,
            )
        ],
    )
    metrics = merge_weight_sync_metrics(
        [source],
        [
            EngineUpdateResult(
                engine_id=0,
                rank_base=0,
                attempt_id=4,
                target_version=4,
                success=True,
                update_success=True,
                end_success=True,
                recv_apply_seconds=0.2,
            )
        ],
    )
    assert metrics["delta/payload_bytes"] == 0.0
    assert metrics["delta/full_bytes"] == 0.0
    assert metrics["delta/delta_bytes"] == 0.0
    assert metrics["delta/metadata_bytes"] > 0.0
    assert metrics["delta/control_bytes"] > 0.0
    assert metrics["delta/frames"] == 1.0
    assert metrics["delta/skip_tasks"] == 6.0
    assert metrics["delta/delta_tasks"] == 0.0
    assert metrics["delta/full_tasks"] == 0.0


def test_full_round_reason_reported():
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
        rollout_reports=[
            _receiver(
                attempt_id=1,
                target_version=1,
                sync_mode=SyncMode.FULL,
                receiver_rules=ReceiverRules(manifest_digest="d"),
            )
        ],
    )
    metrics = merge_weight_sync_metrics([source], [])
    assert metrics["delta/sync_mode"] == 0.0
    assert metrics["delta/fallback_full"] == 1.0
    assert metrics["delta/full_reason/MANDATORY_RELOAD"] == 1.0


def test_missing_rollout_metrics_are_absent_not_zero_and_true_zero_kept():
    source = _report(rollout_reports=[])
    metrics = merge_weight_sync_metrics([source], [])
    assert "mem/delta_peak_rollout" not in metrics
    assert "timing/sync_recv_apply" not in metrics
    source_zero = _report(rollout_reports=[_receiver(peak_memory_bytes=0)])
    metrics_zero = merge_weight_sync_metrics([source_zero], [])
    assert metrics_zero["mem/delta_peak_rollout"] == 0.0
    source_multi = _report(
        rollout_reports=[
            _receiver(rank=2, peak_memory_bytes=1024),
            _receiver(rank=3, peak_memory_bytes=4096),
        ]
    )
    assert merge_weight_sync_metrics([source_multi], [])[
        "mem/delta_peak_rollout"
    ] == 4096.0
