"""Round planning, control/report assembly and sender execution helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Sequence

import time

import torch

from coda.delta_sync.contribution import ContributionTable
from coda.delta_sync.pack import (
    PackStats,
    StreamingBitmapSource,
    StreamingWeightPacker,
)
from coda.delta_sync.plan import (
    DependencyGroup,
    Plan,
    all_reduce_decision_inputs,
    build_plan,
    count_local_changes,
)
from coda.delta_sync.reports import (
    RolloutRankReport,
    WeightSyncReport,
    validate_rollout_reports,
)
from coda.delta_sync.tracker import DeltaBitmapTracker
from coda.delta_sync.tracker_attach import _attr
from coda.delta_sync.types import FullSendReason, TensorEncoding, is_delta
from coda.transfer_mesh.protocol import (
    ManifestEntry,
    PROTOCOL_VERSION,
    RoundControl,
    SyncMode,
    TransferMode,
    manifest_digest,
    validate_manifest_entries,
)


# ---------------------------------------------------------------------------
# Report structures and round helpers
# ---------------------------------------------------------------------------


def rules_force_full_reason(
    previous_digest: str,
    new_digest: str,
    base_reason: Optional[FullSendReason] = None,
) -> Optional[FullSendReason]:
    """Force FULL for the round in which receiver rules changed."""
    if new_digest != previous_digest and (previous_digest or new_digest):
        return base_reason or FullSendReason.RECEIVER_RULES_CHANGED
    return base_reason


def _plan_counts(plan: Optional[Plan]) -> tuple[int, int, int]:
    if plan is None:
        return 0, 0, 0
    encodings = plan.encodings
    skip = sum(1 for enc in encodings if enc is TensorEncoding.SKIP)
    delta = sum(1 for enc in encodings if is_delta(enc))
    full = sum(1 for enc in encodings if enc is TensorEncoding.FULL)
    return skip, delta, full


def _populate_table_report(
    report: WeightSyncReport,
    table: ContributionTable,
    plan: Optional[Plan],
    mapping_types: Sequence[str],
) -> None:
    skip, delta, full = _plan_counts(plan)
    report.planned_skip = skip
    report.planned_delta = delta
    report.planned_full = full
    total_elements = 0
    changed_count = 0
    reason_counts: dict[str, int] = {}
    groups: dict[str, dict[str, int]] = {}
    for index, spec in enumerate(table.tensors):
        numel = int(spec.numel)
        changed = 0
        if plan is not None:
            encoding = plan.encoding_for(index)
            changed = int(plan.changed_counts[index]) if encoding is not TensorEncoding.FULL else 0
            reason = plan.reason_for(index)
            if reason is not None:
                reason_counts[reason.name] = reason_counts.get(reason.name, 0) + 1
        else:
            encoding = TensorEncoding.FULL
            reason = spec.full_send_reason
            if reason is not None:
                reason_counts[reason.name] = reason_counts.get(reason.name, 0) + 1
        total_elements += numel
        changed_count += changed
        label = mapping_types[index] if index < len(mapping_types) else "unknown"
        item = groups.setdefault(
            label,
            {
                "tensors": 0,
                "skip_tensors": 0,
                "delta_tensors": 0,
                "full_tensors": 0,
                "total_elements": 0,
                "changed_count": 0,
            },
        )
        item["tensors"] += 1
        item["total_elements"] += numel
        item["changed_count"] += changed
        if encoding is TensorEncoding.SKIP:
            item["skip_tensors"] += 1
        elif is_delta(encoding):
            item["delta_tensors"] += 1
        else:
            item["full_tensors"] += 1
    report.total_elements = total_elements
    report.changed_count = changed_count
    report.full_reason_counts = reason_counts
    report.group_stats = groups
    if plan is not None:
        reasons = [r for r in plan.reasons if r is not None]
        if reasons:
            report.full_send_reason = reasons[0]


def build_full_plan(
    table: ContributionTable,
    meta,
    *,
    reason: Optional[FullSendReason] = None,
    groups: Optional[Sequence[DependencyGroup]] = None,
) -> Plan:
    """Plan with every tensor FULL (and every fixed-FULL reason preserved)."""
    counts = [0] * table.tensor_count
    flags = [True] * table.tensor_count
    plan = build_plan(
        table,
        counts,
        flags,
        groups=groups,
        dense_fallback_byte_ratio=0.0,
        table_epoch=int(_attr(meta, "table_epoch", 0) or 0),
        attempt_id=int(_attr(meta, "attempt_id", 0) or 0),
        base_version=int(_attr(meta, "base_version", 0) or 0),
        default_flag_reason=reason or FullSendReason.MANDATORY_RELOAD,
    )
    # Static non-countable tensors keep their own reason from build_plan.
    return plan


def build_delta_plan(
    table: ContributionTable,
    tracker: Optional[DeltaBitmapTracker],
    meta,
    *,
    rank: int,
    group=None,
    dense_fallback_byte_ratio: float = 0.8,
    index_encoding: bool = True,
    groups: Optional[Sequence[DependencyGroup]] = None,
    force_full_reason: Optional[FullSendReason] = None,
) -> Plan:
    """Reduce local changed counts and finalize the round plan."""
    if force_full_reason is not None or tracker is None:
        return build_full_plan(
            table,
            meta,
            reason=force_full_reason or FullSendReason.TRACKER_UNAVAILABLE,
            groups=groups,
        )
    local_counts = count_local_changes(table, rank, tracker.rank_bitmap)
    local_flags = torch.zeros(table.tensor_count, dtype=torch.bool)
    local_invalid = bool(tracker.round_invalidated) or bool(
        getattr(tracker, "fallback_shard_ids", ())
    )
    decision = all_reduce_decision_inputs(
        table,
        local_counts,
        local_flags,
        local_invalid,
        group=group,
        device=local_counts.device,
    )
    return build_plan(
        table,
        decision.changed_counts,
        decision.full_flags,
        round_invalidated=decision.round_invalidated,
        dense_fallback_byte_ratio=dense_fallback_byte_ratio,
        groups=groups,
        index_encoding=index_encoding,
        table_epoch=int(_attr(meta, "table_epoch", 0) or 0),
        attempt_id=int(_attr(meta, "attempt_id", 0) or 0),
        base_version=int(_attr(meta, "base_version", 0) or 0),
    )


def table_manifest_entries(table: ContributionTable) -> tuple[ManifestEntry, ...]:
    entries = tuple(
        ManifestEntry(
            tensor_id=spec.tensor_id,
            hf_name=spec.hf_name,
            shape=tuple(spec.shape),
            dtype=str(spec.dtype),
        )
        for spec in table.tensors
    )
    validate_manifest_entries(entries)
    return entries


def build_round_control(
    table: ContributionTable,
    plan: Plan,
    meta,
    *,
    receiver_rules_digest: str = "",
) -> RoundControl:
    entries = table_manifest_entries(table)
    raw_sync = _attr(meta, "sync_mode", SyncMode.FULL)
    if isinstance(raw_sync, SyncMode):
        sync_mode = raw_sync
    else:
        sync_mode = SyncMode(str(raw_sync).lower().split(".")[-1])
    return RoundControl(
        sync_mode=sync_mode,
        protocol_version=int(_attr(meta, "protocol_version", PROTOCOL_VERSION)),
        delta_enabled=bool(_attr(meta, "delta_enabled", False)),
        table_epoch=int(_attr(meta, "table_epoch", 0) or 0),
        attempt_id=int(_attr(meta, "attempt_id", 0) or 0),
        base_version=int(_attr(meta, "base_version", 0) or 0),
        target_version=int(_attr(meta, "target_version", 0) or 0),
        group_epoch=int(_attr(meta, "group_epoch", 0) or 0),
        manifest=list(entries),
        manifest_digest=manifest_digest(entries),
        plan=plan.encodings_bytes() if sync_mode is SyncMode.DELTA else b"",
        tensor_count=table.tensor_count,
        receiver_rules_digest=receiver_rules_digest,
    )


class _SegmentTimer:
    """Measure overlapping phase durations independently (never summed)."""

    def __init__(self) -> None:
        self.segments: dict[str, float] = {}

    def run(self, name: str, fn: Callable[[], Any]) -> Any:
        cuda = torch.cuda.is_available()
        if cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            try:
                return fn()
            finally:
                end_event.record()
                end_event.synchronize()
                self.segments[name] = self.segments.get(name, 0.0) + (
                    start_event.elapsed_time(end_event) / 1000.0
                )
        start = time.perf_counter()
        try:
            return fn()
        finally:
            self.segments[name] = self.segments.get(name, 0.0) + (
                time.perf_counter() - start
            )


def _reset_peak_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _peak_memory_bytes() -> int:
    if torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return 0


def _channel_stats_snapshot(channel):
    """Capture cumulative channel counters before a round when available."""
    getter = getattr(channel, "get_byte_stats", None)
    if not callable(getter):
        return None
    return getter()


def _diff_stats(current, before, attr: str) -> int:
    value = int(getattr(current, attr, 0))
    if before is None:
        return value
    return value - int(getattr(before, attr, 0))


def _fill_channel_stats(
    report: WeightSyncReport,
    channel,
    *,
    is_broadcast_source: bool,
    before=None,
) -> None:
    stats = channel.get_byte_stats()
    if before is not None:
        full_bytes = _diff_stats(stats, before, "full_bytes")
        delta_bytes = _diff_stats(stats, before, "delta_bytes")
        metadata_bytes = _diff_stats(stats, before, "metadata_bytes")
        control_bytes = _diff_stats(stats, before, "control_bytes")
        frames = _diff_stats(stats, before, "frames")
        total_payload = _diff_stats(stats, before, "total_payload_bytes")
    else:
        full_bytes = int(stats.full_bytes)
        delta_bytes = int(stats.delta_bytes)
        metadata_bytes = int(stats.metadata_bytes)
        control_bytes = int(stats.control_bytes)
        frames = int(stats.frames)
        total_payload = int(stats.total_payload_bytes)
    report.full_bytes_sent = full_bytes
    report.delta_bytes_sent = delta_bytes
    report.metadata_bytes = metadata_bytes
    report.control_bytes = control_bytes
    report.frames = frames
    if is_broadcast_source:
        report.payload_bytes_sent = total_payload
        report.bucket_only_payload_bytes = 0
    else:
        report.payload_bytes_sent = 0
        report.bucket_only_payload_bytes = total_payload
        report.full_bytes_sent = 0
        report.delta_bytes_sent = 0


def _make_report(
    *,
    rank: int,
    is_broadcast_source: bool,
    mode: TransferMode,
    sync_mode: SyncMode,
    protocol_version: int,
    attempt_id: int,
    base_version: int,
    target_version: int,
    table_epoch: int,
    group_epoch: int,
    full_send_reason: Optional[FullSendReason] = None,
    receiver_rules_digest: str = "",
) -> WeightSyncReport:
    return WeightSyncReport(
        rank=rank,
        is_broadcast_source=bool(is_broadcast_source),
        mode=mode,
        sync_mode=sync_mode,
        protocol_version=protocol_version,
        attempt_id=attempt_id,
        base_version=base_version,
        target_version=target_version,
        table_epoch=table_epoch,
        group_epoch=group_epoch,
        full_send_reason=full_send_reason,
        receiver_rules_digest=receiver_rules_digest,
    )


def run_legacy_full_round(
    export_fn: Callable[[], Iterable[tuple[str, torch.Tensor]]],
    channel,
    meta,
    *,
    is_broadcast_source: bool,
    full_send_reason: Optional[FullSendReason] = None,
) -> tuple[WeightSyncReport, set[str]]:
    """Mode A legacy full round (legacy frames)."""
    timer = _SegmentTimer()
    raw_mode = _attr(meta, "mode", TransferMode.A)
    if isinstance(raw_mode, TransferMode):
        mode_enum = raw_mode
    else:
        mode_enum = TransferMode(str(raw_mode).upper())
    report = _make_report(
        rank=int(_attr(meta, "rank", 0) or 0),
        is_broadcast_source=is_broadcast_source,
        mode=mode_enum,
        sync_mode=SyncMode.FULL,
        protocol_version=int(_attr(meta, "protocol_version", 1)),
        attempt_id=int(_attr(meta, "attempt_id", 0) or 0),
        base_version=int(_attr(meta, "base_version", 0) or 0),
        target_version=int(_attr(meta, "target_version", 0) or 0),
        table_epoch=int(_attr(meta, "table_epoch", 0) or 0),
        group_epoch=int(_attr(meta, "group_epoch", 0) or 0),
        full_send_reason=full_send_reason or FullSendReason.DELTA_DISABLED,
    )
    _reset_peak_memory()
    stats_before = _channel_stats_snapshot(channel)
    names: set[str] = set()

    def send_all():
        hf_weights = export_fn()
        for name, tensor in hf_weights:
            names.add(name)
            channel.send((name, tensor))
        channel.send(None, flush=True)

    timer.run("sync_send", send_all)
    report.planned_full = len(names)
    report.segment_seconds = dict(timer.segments)
    report.segment_seconds.setdefault("delta_hook", 0.0)
    _fill_channel_stats(
        report,
        channel,
        is_broadcast_source=is_broadcast_source,
        before=stats_before,
    )
    report.memory_peak_bytes = _peak_memory_bytes()
    return report, names


def run_packed_round(
    export_fn: Callable[[], Iterable[tuple[str, torch.Tensor]]],
    table: ContributionTable,
    plan: Plan,
    tracker: Optional[DeltaBitmapTracker],
    channel,
    control: RoundControl,
    *,
    rank: int,
    world_size: int,
    reorder_rank: int = 0,
    group=None,
    is_broadcast_source: bool,
    mapping_types: Sequence[str],
    window_bytes: Optional[int] = None,
    tile_bits: Optional[int] = None,
) -> tuple[WeightSyncReport, PackStats, set[str]]:
    """Mode C round: decision -> streaming reorder -> packer -> channel."""
    from coda.delta_sync.pack import DEFAULT_TILE_BITS, DEFAULT_WINDOW_BYTES

    timer = _SegmentTimer()
    report = _make_report(
        rank=rank,
        is_broadcast_source=is_broadcast_source,
        mode=TransferMode.C,
        sync_mode=control.sync_mode,
        protocol_version=control.protocol_version,
        attempt_id=control.attempt_id,
        base_version=control.base_version,
        target_version=control.target_version,
        table_epoch=control.table_epoch,
        group_epoch=control.group_epoch,
        receiver_rules_digest=control.receiver_rules_digest,
    )
    _reset_peak_memory()
    stats_before = _channel_stats_snapshot(channel)
    _populate_table_report(report, table, plan, mapping_types)
    stats = PackStats()
    names: set[str] = set()
    local_bitmap = (
        tracker.rank_bitmap
        if tracker is not None
        else torch.zeros(1, dtype=torch.uint8)
    )
    source = StreamingBitmapSource(
        table,
        plan,
        local_bitmap,
        rank=rank,
        world_size=world_size,
        reorder_rank=reorder_rank,
        group=group,
        window_bytes=window_bytes or DEFAULT_WINDOW_BYTES,
        tile_bits=tile_bits or DEFAULT_TILE_BITS,
    )
    packer = StreamingWeightPacker(
        table,
        plan,
        source,
        channel,
        broadcast_source=is_broadcast_source,
        control=control,
    )

    def export_stream():
        for name, tensor in export_fn():
            names.add(name)
            yield name, tensor

    def run_pack():
        nonlocal stats
        stats = packer.run(export_stream())

    timer.run("sync_send", run_pack)
    report.segment_seconds.update(packer.segment_seconds)
    if tracker is not None and hasattr(tracker, "consume_hook_seconds"):
        report.segment_seconds["delta_hook"] = tracker.consume_hook_seconds()
    else:
        report.segment_seconds.setdefault("delta_hook", 0.0)
    reports: list[RolloutRankReport] = []
    if hasattr(channel, "exchange_rollout_reports"):
        reports = channel.exchange_rollout_reports(None)
    if is_broadcast_source:
        report.rollout_reports = list(reports)
        channel_world = int(getattr(channel, "world_size", world_size))
        validation = validate_rollout_reports(
            reports,
            expected_ranks=range(world_size, channel_world),
            attempt_id=control.attempt_id,
            target_version=control.target_version,
            sync_mode=control.sync_mode,
            require_rules_for_full=(control.sync_mode is SyncMode.FULL),
        )
        if not validation.ok:
            report.receiver_failure = validation.error
            report.receiver_failed_ranks = validation.failed_ranks
    report.planned_skip = stats.skip_tensors
    report.planned_delta = stats.delta_tensors
    report.planned_full = stats.full_tensors
    report.delta_index_tensors = stats.delta_index_tensors
    report.delta_index_bytes = stats.delta_index_bytes
    _fill_channel_stats(
        report,
        channel,
        is_broadcast_source=is_broadcast_source,
        before=stats_before,
    )
    report.segment_seconds.update(timer.segments)
    report.memory_peak_bytes = _peak_memory_bytes()
    report.success = bool(report.train_success and not report.receiver_failure)
    return report, stats, names
