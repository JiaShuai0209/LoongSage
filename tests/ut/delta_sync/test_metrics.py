"""weight_sync metric merge tests (13 compact metrics + INFO log details)."""

from __future__ import annotations

import json

import pytest

from coda.delta_sync.metrics import (
    GB,
    format_weight_sync_log,
    merge_weight_sync_metrics,
)
from coda.delta_sync.receiver_rules import ReceiverRules
from coda.delta_sync.reports import (
    EngineUpdateResult,
    RolloutRankReport,
    WeightSyncReport,
)
from coda.delta_sync.types import FullSendReason
from coda.transfer_mesh.protocol import SyncMode, TransferMode

EXPECTED_KEYS = {
    "weight_sync/send_export_time_s",
    "weight_sync/send_encode_time_s",
    "weight_sync/send_transfer_wait_time_s",
    "weight_sync/recv_wait_time_s",
    "weight_sync/recv_delta_time_s",
    "weight_sync/recv_raw_tensor_time_s",
    "weight_sync/sent_GB",
    "weight_sync/sent_raw_tensor_GB",
    "weight_sync/sent_delta_pos_GB",
    "weight_sync/sent_delta_val_GB",
    "weight_sync/param_changed_ratio",
}


def _report(**overrides):
    base = dict(
        rank=0,
        is_broadcast_source=True,
        attempt_id=3,
        base_version=2,
        target_version=3,
        mode=TransferMode.C,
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


def test_merged_metrics_has_exact_13_weight_sync_keys_and_values():
    rules = ReceiverRules(manifest_digest="d")
    source = _report(
        rank=0,
        planned_skip=3,
        planned_delta=2,
        planned_full=1,
        changed_count=5,
        total_elements=100,
        full_bytes_sent=500,
        delta_pos_bytes_sent=120,
        delta_val_bytes_sent=80,
        send_export_seconds=0.2,
        send_encode_seconds=0.5,
        send_transfer_wait_seconds=0.3,
        extra_memory_bytes=2_000_000_000,
        memory_peak_bytes=4_000_000_000,
        full_send_reason=FullSendReason.RECEIVER_NON_DIRECT,
        full_reason_counts={"RECEIVER_NON_DIRECT": 1},
        segment_seconds={
            "delta_hook": 0.01,
            "delta_gather": 0.02,
            "delta_reorder": 0.03,
            "delta_pack": 0.04,
            "send_export": 0.2,
            "sync_send": 1.0,
        },
        rollout_reports=[
            _receiver(
                2,
                receiver_rules=rules,
                wait_seconds=0.4,
                delta_seconds=0.3,
                raw_tensor_seconds=0.1,
                extra_memory_bytes=3_000_000_000,
                peak_memory_bytes=5_000_000_000,
            ),
            _receiver(
                3,
                wait_seconds=0.7,
                delta_seconds=0.2,
                raw_tensor_seconds=0.05,
                extra_memory_bytes=1_000_000_000,
            ),
        ],
    )
    non_source = _report(
        rank=1,
        is_broadcast_source=False,
        changed_count=5,
        total_elements=100,
        extra_memory_bytes=1_500_000_000,
        memory_peak_bytes=9_000_000_000,
        segment_seconds={"sync_send": 0.9},
    )
    metrics = merge_weight_sync_metrics(
        [non_source, source],
        [
            EngineUpdateResult(
                engine_id=0,
                rank_base=0,
                attempt_id=3,
                target_version=3,
                success=True,
                update_success=True,
                end_success=True,
                recv_apply_seconds=0.8,
            )
        ],
    )
    assert set(metrics) == EXPECTED_KEYS
    assert metrics["weight_sync/send_export_time_s"] == 0.2
    assert metrics["weight_sync/send_encode_time_s"] == 0.5
    assert metrics["weight_sync/send_transfer_wait_time_s"] == 0.3
    assert metrics["weight_sync/recv_wait_time_s"] == 0.7
    assert metrics["weight_sync/recv_delta_time_s"] == 0.3
    assert metrics["weight_sync/recv_raw_tensor_time_s"] == 0.1
    assert metrics["weight_sync/sent_GB"] == (500 + 120 + 80) / GB
    assert metrics["weight_sync/sent_raw_tensor_GB"] == 500 / GB
    assert metrics["weight_sync/sent_delta_pos_GB"] == 120 / GB
    assert metrics["weight_sync/sent_delta_val_GB"] == 80 / GB
    assert metrics["weight_sync/param_changed_ratio"] == 0.05


def test_metrics_require_exactly_one_broadcast_source():
    a = _report(rank=0, is_broadcast_source=False)
    b = _report(rank=1, is_broadcast_source=False)
    with pytest.raises(ValueError, match="exactly one"):
        merge_weight_sync_metrics([a, b])
    c = _report(rank=1, is_broadcast_source=True)
    with pytest.raises(ValueError, match="exactly one"):
        merge_weight_sync_metrics([_report(rank=0, is_broadcast_source=True), c])
    metrics = merge_weight_sync_metrics([a, c])
    assert set(metrics) == EXPECTED_KEYS


def test_full_mode_a_metrics_zero_delta_and_raw_only():
    source = _report(
        rank=0,
        mode=TransferMode.A,
        sync_mode=SyncMode.FULL,
        planned_skip=0,
        planned_delta=0,
        planned_full=6,
        full_send_reason=FullSendReason.DELTA_DISABLED,
        full_bytes_sent=1000,
        send_export_seconds=0.4,
        send_encode_seconds=0.6,
        send_transfer_wait_seconds=0.0,
        rollout_reports=[
            _receiver(
                sync_mode=SyncMode.FULL,
                wait_seconds=0.1,
                delta_seconds=0.0,
                raw_tensor_seconds=1.2,
                extra_memory_bytes=0,
            )
        ],
    )
    metrics = merge_weight_sync_metrics([source], [])
    assert metrics["weight_sync/sent_GB"] == 1000 / GB
    assert metrics["weight_sync/sent_raw_tensor_GB"] == 1000 / GB
    assert metrics["weight_sync/sent_delta_pos_GB"] == 0.0
    assert metrics["weight_sync/sent_delta_val_GB"] == 0.0
    assert metrics["weight_sync/recv_delta_time_s"] == 0.0
    assert metrics["weight_sync/recv_wait_time_s"] == 0.1
    assert metrics["weight_sync/recv_raw_tensor_time_s"] == 1.2


def test_missing_rollout_reports_yield_zero_receiver_metrics():
    source = _report(rollout_reports=[])
    metrics = merge_weight_sync_metrics([source], [])
    assert set(metrics) == EXPECTED_KEYS
    assert metrics["weight_sync/recv_wait_time_s"] == 0.0
    assert metrics["weight_sync/recv_delta_time_s"] == 0.0
    assert metrics["weight_sync/recv_raw_tensor_time_s"] == 0.0


def test_format_weight_sync_log_contains_details():
    source = _report(
        planned_skip=6,
        planned_delta=2,
        planned_full=1,
        full_reason_counts={"UNSUPPORTED_MAPPING": 2, "RECEIVER_NON_DIRECT": 1},
        full_bytes_sent=500_000_000,
        delta_pos_bytes_sent=120_000_000,
        delta_val_bytes_sent=80_000_000,
        extra_memory_bytes=1_000_000_000,
        memory_peak_bytes=2_000_000_000,
        segment_seconds={"delta_hook": 0.01, "delta_pack": 0.02, "sync_send": 0.5},
        rollout_reports=[
            _receiver(
                peak_memory_bytes=3_000_000_000,
                wait_seconds=0.1,
                delta_seconds=0.2,
                raw_tensor_seconds=0.3,
            )
        ],
    )
    details = json.loads(format_weight_sync_log([source], [], recovery_seconds=0.25))
    assert details["sync_mode"] == "delta"
    assert details["full_reason"] == {"UNSUPPORTED_MAPPING": 2, "RECEIVER_NON_DIRECT": 1}
    assert details["skip_tensors"] == 6
    assert details["delta_tensors"] == 2
    assert details["raw_tensors"] == 1
    assert details["segments"]["delta_pack"] == 0.02
    assert details["tracker_hook_s"] == 0.01
    assert details["train_peak_mem_GB"] == 2.0
    assert details["rollout_peak_mem_GB"] == 3.0
    assert details["train_sync_extra_mem_GB"] == 1.0
    assert details["rollout_sync_extra_mem_GB"] == 0.0
    assert details["recovery_s"] == 0.25
    assert details["sent_GB"] == 0.7

def test_format_weight_sync_log_includes_round_force_reason():
    source = _report(
        sync_mode=SyncMode.FULL,
        round_force_reason="PERIODIC_RESYNC",
        full_reason_counts={"PERIODIC_RESYNC": 4, "UNSUPPORTED_MAPPING": 1},
    )
    details = json.loads(format_weight_sync_log([source], []))
    assert details["round_force_reason"] == "PERIODIC_RESYNC"
    assert details["full_reason"] == {
        "PERIODIC_RESYNC": 4,
        "UNSUPPORTED_MAPPING": 1,
    }

