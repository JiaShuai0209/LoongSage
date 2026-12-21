"""Delta-sync decision planning, collective reduction and Pass 2 verification."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import torch
import torch.distributed as dist

from coda.delta_sync import bitmap
from coda.delta_sync.contribution import (
    ContributionTable,
    OutputTensorSpec,
    intervals_for_rank,
)
from coda.delta_sync.types import FullSendReason, TensorEncoding, is_delta
from coda.transfer_mesh.protocol import mask_bytes

_PLAN_MAGIC = b"DSYNCPL1"
_PLAN_VERSION = 1
_REASON_CODES: dict[FullSendReason, int] = {
    reason: index for index, reason in enumerate(FullSendReason)
}
_NO_REASON = 0xFFFF


class PlanMismatchError(RuntimeError):
    """Pass 2 recomputed popcounts disagree with the broadcast plan."""


@dataclass(frozen=True, slots=True)
class DependencyGroup:
    """Tensors that must be reloaded together through the original loader."""

    member_ids: tuple[int, ...]
    reload_full: bool = True
    group_id: str = ""


@dataclass(frozen=True, slots=True)
class DecisionInputs:
    changed_counts: tuple[int, ...]
    full_flags: tuple[bool, ...]
    round_invalidated: bool


@dataclass(frozen=True, slots=True)
class Plan:
    """Immutable per-round encoding plan; broadcast once and never edited."""

    encodings: tuple[TensorEncoding, ...]
    reasons: tuple[Optional[FullSendReason], ...]
    changed_counts: tuple[int, ...]
    round_invalidated: bool
    table_epoch: int
    attempt_id: int
    base_version: int

    def encoding_for(self, tensor_id: int) -> TensorEncoding:
        return self.encodings[tensor_id]

    def reason_for(self, tensor_id: int) -> Optional[FullSendReason]:
        return self.reasons[tensor_id]

    def skip_ids(self) -> tuple[int, ...]:
        return tuple(
            i for i, enc in enumerate(self.encodings) if enc is TensorEncoding.SKIP
        )

    def delta_ids(self) -> tuple[int, ...]:
        return tuple(
            i for i, enc in enumerate(self.encodings) if is_delta(enc)
        )

    def full_ids(self) -> tuple[int, ...]:
        return tuple(
            i for i, enc in enumerate(self.encodings) if enc is TensorEncoding.FULL
        )

    def encodings_bytes(self) -> bytes:
        return bytes(int(enc.value) for enc in self.encodings)

    def to_bytes(self) -> bytes:
        """Deterministic serialization shared by every rank after reduction."""
        parts = [
            _PLAN_MAGIC,
            struct.pack(
                "<H?qqqI",
                _PLAN_VERSION,
                self.round_invalidated,
                self.table_epoch,
                self.attempt_id,
                self.base_version,
                len(self.encodings),
            ),
        ]
        for enc, reason, count in zip(
            self.encodings, self.reasons, self.changed_counts
        ):
            code = _NO_REASON if reason is None else _REASON_CODES[reason]
            parts.append(struct.pack("<BHq", int(enc.value), code, int(count)))
        return b"".join(parts)


def groups_from_table(table: ContributionTable) -> tuple[DependencyGroup, ...]:
    """Derive dependency groups from ``OutputTensorSpec.group_ids``."""
    by_id: dict[str, list[int]] = {}
    for spec in table.tensors:
        for group_id in spec.group_ids:
            by_id.setdefault(group_id, []).append(spec.tensor_id)
    return tuple(
        DependencyGroup(member_ids=tuple(ids), group_id=group_id)
        for group_id, ids in by_id.items()
    )


def count_local_changes(
    table: ContributionTable,
    rank: int,
    local_bitmap: torch.Tensor,
) -> torch.Tensor:
    """Count changed bits contributed by ``rank`` for every output tensor."""
    device = local_bitmap.device
    counts = torch.zeros(table.tensor_count, dtype=torch.int64, device=device)
    intervals = intervals_for_rank(table, rank)
    if intervals is None or intervals.starts.numel() == 0:
        return counts
    per_interval = bitmap.popcount_ranges(
        local_bitmap,
        intervals.starts.to(device=device),
        intervals.lengths.to(device=device),
    )
    counts.index_add_(0, intervals.tensor_ids.to(device=device), per_interval)
    return counts


def all_reduce_decision_inputs(
    table: ContributionTable,
    local_changed_counts: torch.Tensor,
    local_full_flags: torch.Tensor,
    round_invalidated: bool,
    *,
    group: Optional[dist.ProcessGroup] = None,
    device: Optional[torch.device] = None,
) -> DecisionInputs:
    """One SUM reduction over ``int64[2L + 1]`` for all training ranks."""
    tensor_count = table.tensor_count
    if local_changed_counts.numel() != tensor_count:
        raise ValueError(
            f"local_changed_counts length {local_changed_counts.numel()} != {tensor_count}"
        )
    if local_full_flags.numel() != tensor_count:
        raise ValueError(
            f"local_full_flags length {local_full_flags.numel()} != {tensor_count}"
        )
    target_device = device if device is not None else local_changed_counts.device
    vector = torch.zeros(
        2 * tensor_count + 1, dtype=torch.int64, device=target_device
    )
    vector[:tensor_count] = local_changed_counts.to(
        device=target_device, dtype=torch.int64
    )
    vector[tensor_count : 2 * tensor_count] = local_full_flags.to(
        device=target_device, dtype=torch.int64
    )
    vector[-1] = 1 if round_invalidated else 0
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(vector, op=dist.ReduceOp.SUM, group=group)
    global_counts = tuple(int(x) for x in vector[:tensor_count].tolist())
    global_flags = tuple(bool(x) for x in vector[tensor_count : 2 * tensor_count].tolist())
    return DecisionInputs(
        changed_counts=global_counts,
        full_flags=global_flags,
        round_invalidated=bool(int(vector[-1].item())),
    )


def build_plan(
    table: ContributionTable,
    global_counts: Sequence[int],
    global_full_flags: Optional[Sequence[bool]] = None,
    *,
    round_invalidated: bool = False,
    dense_fallback_byte_ratio: float = 0.8,
    groups: Optional[Sequence[DependencyGroup]] = None,
    table_epoch: int = 0,
    attempt_id: int = 0,
    base_version: int = 0,
    default_flag_reason: FullSendReason = FullSendReason.RANK_FLAGGED,
    extra_full_reasons: Optional[Mapping[int, FullSendReason]] = None,
    index_encoding: bool = True,
) -> Plan:
    """Finalize per-tensor encodings from globally reduced counts."""
    if dense_fallback_byte_ratio < 0:
        raise ValueError("dense_fallback_byte_ratio must be non-negative")
    tensor_count = table.tensor_count
    if len(global_counts) != tensor_count:
        raise ValueError(
            f"global_counts length {len(global_counts)} != {tensor_count}"
        )
    if global_full_flags is None:
        full_flags = [False] * tensor_count
    else:
        if len(global_full_flags) != tensor_count:
            raise ValueError(
                f"global_full_flags length {len(global_full_flags)} != {tensor_count}"
            )
        full_flags = [bool(flag) for flag in global_full_flags]
    counts = [int(count) for count in global_counts]
    for tensor_id, count in enumerate(counts):
        if count < 0:
            raise ValueError(f"negative changed count {count} for tensor {tensor_id}")

    encodings: list[TensorEncoding] = [TensorEncoding.SKIP] * tensor_count
    reasons: list[Optional[FullSendReason]] = [None] * tensor_count
    extra = dict(extra_full_reasons or {})

    if round_invalidated:
        for tensor_id in range(tensor_count):
            encodings[tensor_id] = TensorEncoding.FULL
            reasons[tensor_id] = FullSendReason.ROUND_INVALIDATED
        return _make_plan(
            encodings, reasons, counts, True, table_epoch, attempt_id, base_version
        )

    for tensor_id, spec in enumerate(table.tensors):
        if not spec.countable:
            encodings[tensor_id] = TensorEncoding.FULL
            reasons[tensor_id] = spec.full_send_reason
            continue
        if full_flags[tensor_id]:
            encodings[tensor_id] = TensorEncoding.FULL
            reasons[tensor_id] = extra.get(tensor_id, default_flag_reason)
            continue
        count = counts[tensor_id]
        if count == 0:
            encodings[tensor_id] = TensorEncoding.SKIP
            reasons[tensor_id] = None
            continue
        chosen = choose_delta_encoding(spec.numel, count, index_encoding=index_encoding)
        if _exceeds_dense_fallback(spec, count, dense_fallback_byte_ratio, chosen):
            encodings[tensor_id] = TensorEncoding.FULL
            reasons[tensor_id] = FullSendReason.DENSE_FALLBACK
        else:
            encodings[tensor_id] = chosen
            reasons[tensor_id] = None

    all_groups = list(groups_from_table(table) if groups is None else groups)
    if groups is not None:
        derived = groups_from_table(table)
        if derived:
            all_groups = [*derived, *all_groups]
    _apply_dependency_closure(all_groups, table.tensor_count, encodings, reasons)
    return _make_plan(
        encodings, reasons, counts, False, table_epoch, attempt_id, base_version
    )


def _make_plan(
    encodings: Sequence[TensorEncoding],
    reasons: Sequence[Optional[FullSendReason]],
    counts: Sequence[int],
    round_invalidated: bool,
    table_epoch: int,
    attempt_id: int,
    base_version: int,
) -> Plan:
    return Plan(
        encodings=tuple(encodings),
        reasons=tuple(reasons),
        changed_counts=tuple(counts),
        round_invalidated=round_invalidated,
        table_epoch=table_epoch,
        attempt_id=attempt_id,
        base_version=base_version,
    )


def choose_delta_encoding(
    numel: int, changed_count: int, *, index_encoding: bool = True
) -> TensorEncoding:
    """Pick DELTA_INDEX when its position list is smaller than the bitmap."""
    if not index_encoding:
        return TensorEncoding.DELTA
    if mask_bytes(
        TensorEncoding.DELTA_INDEX, int(numel), int(changed_count)
    ) < mask_bytes(TensorEncoding.DELTA, int(numel), 0):
        return TensorEncoding.DELTA_INDEX
    return TensorEncoding.DELTA


def _exceeds_dense_fallback(
    spec: OutputTensorSpec,
    changed_count: int,
    ratio: float,
    encoding: TensorEncoding = TensorEncoding.DELTA,
) -> bool:
    n = spec.numel
    if n <= 0 or changed_count <= 0:
        return False
    mask_len = mask_bytes(encoding, int(n), int(changed_count))
    delta_bytes = mask_len + changed_count * spec.elem_bytes
    full_bytes = n * spec.elem_bytes
    return delta_bytes > ratio * full_bytes


def _apply_dependency_closure(
    groups: Sequence[DependencyGroup],
    tensor_count: int,
    encodings: list[TensorEncoding],
    reasons: list[Optional[FullSendReason]],
) -> None:
    validated: list[DependencyGroup] = []
    for group in groups:
        if not group.member_ids:
            continue
        for member_id in group.member_ids:
            if not 0 <= member_id < tensor_count:
                raise ValueError(f"dependency group refers to unknown tensor {member_id}")
        validated.append(group)
    if not any(group.reload_full for group in validated):
        return
    changed = True
    while changed:
        changed = False
        for group in validated:
            if not group.reload_full:
                continue
            if not any(
                encodings[member_id] is not TensorEncoding.SKIP
                for member_id in group.member_ids
            ):
                continue
            for member_id in group.member_ids:
                if encodings[member_id] is not TensorEncoding.FULL:
                    encodings[member_id] = TensorEncoding.FULL
                    reasons[member_id] = FullSendReason.GROUP_MEMBER_CHANGED
                    changed = True


def verify_pass2_changed_counts(
    table: ContributionTable,
    plan: Plan,
    observed_counts: Mapping[int, int],
) -> None:
    """Pass 2 only verifies popcounts against the already-broadcast plan."""
    if len(plan.encodings) != table.tensor_count:
        raise PlanMismatchError(
            f"plan covers {len(plan.encodings)} tensors, table has {table.tensor_count}"
        )
    unknown = set(observed_counts) - set(range(table.tensor_count))
    if unknown:
        raise PlanMismatchError(f"observed counts for unknown tensors: {sorted(unknown)}")
    for tensor_id, spec in enumerate(table.tensors):
        expected = plan.changed_counts[tensor_id]
        encoding = plan.encodings[tensor_id]
        observed = int(observed_counts[tensor_id]) if tensor_id in observed_counts else None
        if encoding is TensorEncoding.SKIP:
            if observed not in (None, 0):
                raise PlanMismatchError(
                    f"tensor {tensor_id} planned SKIP but Pass 2 counted {observed} changes"
                )
        elif is_delta(encoding):
            if observed is None:
                raise PlanMismatchError(
                    f"tensor {tensor_id} planned DELTA but Pass 2 produced no popcount"
                )
            if observed != expected:
                raise PlanMismatchError(
                    f"tensor {tensor_id} Pass 2 popcount {observed} != plan {expected}"
                )
        elif observed is not None and spec.countable and observed != expected:
            raise PlanMismatchError(
                f"tensor {tensor_id} Pass 2 popcount {observed} != plan {expected}"
            )
