"""Streaming pack of HF output tensors for delta weight sync.

The sender walks the Bridge export in its fixed order.  For every planned
DELTA output, ``StreamingBitmapSource`` advances the deterministic per-tensor
window plan and gathers the HF bitmap on the reorder/broadcast rank; only that
rank materializes the current tensor bitmap, packs the changed values and
releases the bitmap immediately.  Metadata-only plans (SKIP/FULL) do not touch
the window machinery.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, replace
from typing import Iterable, Optional

import torch
import torch.distributed as dist

from coda.delta_sync import bitmap, kernels
from coda.delta_sync.contribution import ContributionTable
from coda.delta_sync.plan import Plan, PlanMismatchError
from coda.delta_sync.reorder import (
    DEFAULT_TILE_BITS,
    DEFAULT_WINDOW_BYTES,
    WindowReorderSession,
    plan_tensor_windows,
)
from coda.delta_sync.types import TensorEncoding, is_delta
from coda.delta_sync.timing import precise_timing_enabled
from coda.transfer_mesh.protocol import (
    ManifestEntry,
    ProtocolError,
    RoundControl,
    SyncMode,
    index_width,
    manifest_digest,
    validate_manifest_entries,
)

logger = logging.getLogger(__name__)


class StreamingBitmapSink:
    """Production single-tensor streaming sink for reordered HF bitmaps.

    Only one tensor's packed HF bitmap (ceil(numel / 8) bytes) is resident at a
    time; boxes are scattered directly into packed bits and released when the
    tensor is complete.  It never materializes a dense bool mask.
    """

    def __init__(
        self, table: ContributionTable, device: Optional[torch.device] = None
    ) -> None:
        self.table = table
        self.device = device or torch.device("cpu")
        self._active_tensor_id: Optional[int] = None
        self._bitmap: Optional[torch.Tensor] = None
        self._bitmap_storage: Optional[torch.Tensor] = None
        self._written_bits = 0
        self.peak_resident_bitmap_bits = 0
        self.peak_resident_bitmap_bytes = 0

    @property
    def active_tensor_id(self) -> Optional[int]:
        return self._active_tensor_id

    def begin_tensor(self, tensor_id: int) -> None:
        if self._active_tensor_id is not None:
            raise RuntimeError(
                f"tensor {self._active_tensor_id} bitmap still active; "
                f"cannot begin tensor {tensor_id}"
            )
        spec = self.table.tensor(tensor_id)
        self._active_tensor_id = tensor_id
        nbytes = bitmap.packed_bytes(spec.numel)
        aligned = kernels.aligned_bitmap_bytes(spec.numel)
        self._bitmap_storage = torch.zeros(
            aligned, dtype=torch.uint8, device=self.device
        )
        self._bitmap = self._bitmap_storage[:nbytes]
        self._written_bits = 0
        self.peak_resident_bitmap_bits = max(
            self.peak_resident_bitmap_bits, nbytes * 8
        )
        self.peak_resident_bitmap_bytes = max(
            self.peak_resident_bitmap_bytes, nbytes
        )

    def _write_box_bits(
        self,
        tensor_id: int,
        hf_bit_offset: int,
        dims: tuple[int, ...],
        hf_strides: tuple[int, ...],
        packed_bits: torch.Tensor,
        bit_length: int,
    ) -> None:
        if tensor_id != self._active_tensor_id or self._bitmap is None:
            raise RuntimeError(
                f"write_box for tensor {tensor_id} while active tensor is "
                f"{self._active_tensor_id}"
            )
        spec = self.table.tensor(tensor_id)
        if bit_length == 0:
            return
        max_offset = hf_bit_offset + sum(
            (dim - 1) * stride for dim, stride in zip(dims, hf_strides)
        )
        if hf_bit_offset < 0 or max_offset >= spec.numel:
            raise ValueError(
                f"box range [{hf_bit_offset}, {max_offset}] outside tensor "
                f"{spec.hf_name!r} of {spec.numel} elements"
            )
        kernels.scatter_box_bits(
            self._bitmap,
            hf_bit_offset,
            tuple(dims),
            tuple(hf_strides),
            packed_bits,
            bit_length,
            bitmap_storage=self._bitmap_storage,
        )
        self._written_bits += bit_length

    def write_packed_box(
        self,
        tensor_id: int,
        hf_bit_offset: int,
        dims: tuple[int, ...],
        hf_strides: tuple[int, ...],
        packed_bits: torch.Tensor,
        bit_length: int,
    ) -> None:
        """Write a box already packed as LSB-first bytes."""
        self._write_box_bits(
            tensor_id, hf_bit_offset, dims, hf_strides, packed_bits, bit_length
        )

    def write_box(
        self,
        tensor_id: int,
        hf_bit_offset: int,
        dims: tuple[int, ...],
        hf_strides: tuple[int, ...],
        values: torch.Tensor,
    ) -> None:
        """Backward-compatible helper accepting dense bool values."""
        if values.dtype is torch.bool:
            bit_length = int(values.numel())
            packed = bitmap.pack_bools(values.reshape(-1).to(self.device))
        else:
            bit_length = 1
            for dim in dims:
                bit_length *= int(dim)
            packed = values
        self._write_box_bits(
            tensor_id, hf_bit_offset, dims, hf_strides, packed, bit_length
        )

    def take_packed(self, tensor_id: int) -> torch.Tensor:
        if tensor_id != self._active_tensor_id or self._bitmap is None:
            raise RuntimeError(
                f"take_packed for tensor {tensor_id} while active tensor is "
                f"{self._active_tensor_id}"
            )
        spec = self.table.tensor(tensor_id)
        if self._written_bits != spec.numel:
            raise RuntimeError(
                f"tensor {tensor_id} bitmap incomplete: wrote "
                f"{self._written_bits} of {spec.numel} bits"
            )
        packed = self._bitmap
        self._active_tensor_id = None
        self._bitmap = None
        self._bitmap_storage = None
        self._written_bits = 0
        return packed


class StreamingBitmapSource:
    """Advance per-output window reorder as the export walks tensors in order.

    ``bitmap_for`` can only move forward through the plan's DELTA outputs.
    Every rank consumes the same per-tensor windows in the same order; only
    ``reorder_rank`` receives and returns the packed HF bitmap, all other ranks
    participate in the collectives and return ``None``.
    """

    def __init__(
        self,
        table: ContributionTable,
        plan: Plan,
        local_bitmap: torch.Tensor,
        *,
        rank: int,
        world_size: int = 1,
        reorder_rank: int = 0,
        group=None,
        window_bytes: int = DEFAULT_WINDOW_BYTES,
        tile_bits: int = DEFAULT_TILE_BITS,
        device: Optional[torch.device] = None,
    ) -> None:
        if window_bytes <= 0:
            raise ValueError("window_bytes must be positive")
        if len(plan.encodings) != table.tensor_count:
            raise ValueError("plan tensor count does not match table")
        self.table = table
        self.plan = plan
        self.rank = rank
        self.reorder_rank = reorder_rank
        self.world_size = world_size
        self.group = group
        self.window_bytes = window_bytes
        self.tile_bits = tile_bits
        self._decision = None
        self._delta_ids = [
            spec.tensor_id
            for spec in table.tensors
            if spec.countable
            and is_delta(plan.encoding_for(spec.tensor_id))
        ]
        self._sink = (
            StreamingBitmapSink(table, device=device or local_bitmap.device)
            if rank == reorder_rank
            else None
        )
        self._session = WindowReorderSession(
            local_bitmap=local_bitmap,
            rank=rank,
            world_size=world_size,
            reorder_rank=reorder_rank,
            group=group,
            sink=self._sink,
            tile_bits=tile_bits,
            device=device,
        )
        self._next_index = 0
        self._finished = False
        self._finish_result = None
        self.peak_resident_bitmap_bits = 0
        self.max_tensor_bitmap_bits = 0
        self.max_window_payload_bits = 0
        self.peak_resident_bitmap_bytes = 0
        self.max_tensor_bitmap_bytes = 0

    @property
    def is_reorder_rank(self) -> bool:
        return self.rank == self.reorder_rank

    def bind_decision(self, decision: "RoundDecision") -> None:
        """Bind the collectively agreed round decision to this source."""
        if self._decision is not None and self._decision != decision:
            raise ProtocolError("source already bound to a different round decision")
        expected_encodings = tuple(
            int(self.plan.encoding_for(spec.tensor_id).value)
            for spec in self.table.tensors
        )
        if decision.plan_encodings != expected_encodings:
            raise ProtocolError("source plan differs from round decision")
        if (
            decision.rank != self.rank
            or decision.reorder_rank != self.reorder_rank
            or decision.window_bytes != self.window_bytes
            or decision.tile_bits != self.tile_bits
        ):
            raise ProtocolError("source parameters differ from round decision")
        self._decision = decision

    @property
    def delta_tensor_ids(self) -> tuple[int, ...]:
        return tuple(self._delta_ids)

    def bitmap_for(self, tensor_id: int) -> Optional[torch.Tensor]:
        if self._finished:
            raise RuntimeError("StreamingBitmapSource is already finished")
        if self._next_index >= len(self._delta_ids):
            raise ValueError(
                f"no more planned DELTA outputs; unexpected tensor {tensor_id}"
            )
        expected_id = self._delta_ids[self._next_index]
        if tensor_id != expected_id:
            raise ValueError(
                f"DELTA outputs must be requested in deterministic order: "
                f"expected tensor {expected_id}, got {tensor_id}"
            )
        spec = self.table.tensor(tensor_id)
        packed_bytes = bitmap.packed_bytes(spec.numel)
        self.max_tensor_bitmap_bits = max(
            self.max_tensor_bitmap_bits, packed_bytes * 8
        )
        self.max_tensor_bitmap_bytes = max(
            self.max_tensor_bitmap_bytes, packed_bytes
        )
        if self._sink is not None:
            self._sink.begin_tensor(tensor_id)
        for window in plan_tensor_windows(
            self.table,
            self.plan,
            tensor_id,
            window_bytes=self.window_bytes,
        ):
            window_bits = window.payload_bytes() * 8
            self.max_window_payload_bits = max(
                self.max_window_payload_bits, window_bits
            )
            if self._sink is not None:
                self.peak_resident_bitmap_bits = max(
                    self.peak_resident_bitmap_bits,
                    packed_bytes * 8 + window_bits,
                )
                self.peak_resident_bitmap_bytes = max(
                    self.peak_resident_bitmap_bytes,
                    packed_bytes + window.payload_bytes(),
                )
            self._session.process_window(window)
        self._next_index += 1
        if self._sink is None:
            return None
        return self._sink.take_packed(tensor_id)

    @property
    def gather_seconds(self) -> float:
        return float(getattr(self._session, "transfer_seconds", 0.0))

    @property
    def reorder_seconds(self) -> float:
        return float(getattr(self._session, "sink_seconds", 0.0))

    def finish(self):
        """Finish all windows and return the reorder stats on reorder rank."""
        if self._finished:
            return self._finish_result
        if self._next_index != len(self._delta_ids):
            remaining = self._delta_ids[self._next_index :]
            raise RuntimeError(
                f"StreamingBitmapSource finished before consuming all DELTA "
                f"outputs: remaining tensor ids {remaining}"
            )
        self._finished = True
        self._finish_result = self._session.finish()
        return self._finish_result


_PACK_TILE_BITS = 1 << 20
_BIT_VIEW_DTYPE = {
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
}


def _bit_view_dtype(dtype: torch.dtype) -> torch.dtype:
    try:
        return _BIT_VIEW_DTYPE[dtype]
    except KeyError as exc:
        raise ValueError(f"unsupported dtype for bit-preserving packing: {dtype}") from exc


def _select_changed_values(
    tensor: torch.Tensor,
    packed_bitmap: torch.Tensor,
    bit_length: int,
    value_count: int,
    *,
    tile_bits: Optional[int] = None,
) -> torch.Tensor:
    """Select changed values into fixed capacity ``value_count`` on device.

    Bitmap tiles are compacted with device-side prefix offsets and scatter into
    a preallocated ``value_count + 1`` buffer; no dynamic boolean indexing and
    no per-tile host reads occur.
    """
    if tile_bits is None:
        tile_bits = _PACK_TILE_BITS
    if tile_bits <= 0:
        raise ValueError("tile_bits must be positive")
    raw_dtype = _bit_view_dtype(tensor.dtype)
    flat = tensor.reshape(-1).view(raw_dtype)
    if value_count == 0:
        return flat[:0].view(tensor.dtype)
    ranges = []
    position = 0
    while position < bit_length:
        chunk = min(tile_bits, bit_length - position)
        ranges.append((position, chunk))
        position += chunk
    counts = torch.stack(
        [
            bitmap.popcount_device(
                bitmap.extract_bits(packed_bitmap, pos, chunk), chunk
            )
            for pos, chunk in ranges
        ]
    )
    offsets = torch.cumsum(counts, dim=0) - counts
    output = torch.empty(
        value_count + 1, dtype=raw_dtype, device=flat.device
    )
    dummy = value_count
    for (pos, chunk), offset in zip(ranges, offsets):
        tile = bitmap.extract_bits(packed_bitmap, pos, chunk)
        mask = bitmap.unpack_bools(tile, chunk)
        if mask.device != flat.device:
            mask = mask.to(flat.device)
        prefix = torch.cumsum(mask.to(torch.int64), dim=0) - 1
        dest_raw = prefix + offset
        writable = mask & (dest_raw < value_count)
        dest = torch.where(
            writable, dest_raw, torch.full_like(prefix, dummy)
        )
        output.scatter_(0, dest, flat[pos : pos + chunk])
    return output[:value_count].view(tensor.dtype)


def _table_manifest_entries(table: ContributionTable) -> tuple[ManifestEntry, ...]:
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


def table_manifest_digest(table: ContributionTable) -> str:
    return manifest_digest(_table_manifest_entries(table))


def _control_fingerprint(control: RoundControl) -> str:
    payload = (
        control.sync_mode.value,
        control.protocol_version,
        bool(control.delta_enabled),
        control.table_epoch,
        control.attempt_id,
        control.base_version,
        control.target_version,
        control.group_epoch,
        control.manifest_digest,
        bytes(control.plan),
        control.tensor_count,
        getattr(control, "receiver_rules_digest", ""),
        tuple(
            (entry.tensor_id, entry.hf_name, tuple(entry.shape), entry.dtype)
            for entry in control.manifest
        ),
    )
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RoundDecision:
    """Canonical per-rank decision compared across the training group."""

    rank: int
    reorder_rank: int
    broadcast_source: bool
    window_bytes: int
    tile_bits: int
    table_tensor_count: int
    table_digest: str
    table_geometry_digest: str
    plan_encodings: tuple[int, ...]
    changed_counts: tuple[int, ...]
    plan_table_epoch: int
    plan_attempt_id: int
    plan_base_version: int
    table_epoch: int
    attempt_id: int
    base_version: int
    target_version: int
    group_epoch: int
    control_present: bool
    control_digest: str
    local_error: str = ""

    @classmethod
    def failure(cls, rank: int, error: str) -> "RoundDecision":
        """Failure vote carrying rank/error and an empty decision."""
        return cls(
            rank=rank,
            reorder_rank=0,
            broadcast_source=False,
            window_bytes=0,
            tile_bits=0,
            table_tensor_count=0,
            table_digest="",
            table_geometry_digest="",
            plan_encodings=(),
            changed_counts=(),
            plan_table_epoch=0,
            plan_attempt_id=0,
            plan_base_version=0,
            table_epoch=0,
            attempt_id=0,
            base_version=0,
            target_version=0,
            group_epoch=0,
            control_present=False,
            control_digest="",
            local_error=error,
        )

    def canonical(self) -> tuple:
        return (
            self.reorder_rank,
            self.window_bytes,
            self.tile_bits,
            self.table_tensor_count,
            self.table_digest,
            self.table_geometry_digest,
            self.plan_encodings,
            self.changed_counts,
            self.plan_table_epoch,
            self.plan_attempt_id,
            self.plan_base_version,
            self.table_epoch,
            self.attempt_id,
            self.base_version,
            self.target_version,
            self.group_epoch,
            self.control_present,
            self.control_digest,
            self.local_error,
        )


def build_round_decision(
    table: ContributionTable,
    plan: Plan,
    *,
    rank: int,
    reorder_rank: int,
    broadcast_source: bool,
    window_bytes: int,
    tile_bits: int,
    control: Optional[RoundControl] = None,
) -> RoundDecision:
    entries = _table_manifest_entries(table)
    if control is not None:
        table_epoch = control.table_epoch
        attempt_id = control.attempt_id
        base_version = control.base_version
        target_version = control.target_version
        group_epoch = control.group_epoch
        control_present = True
        control_digest = _control_fingerprint(control)
    else:
        table_epoch = plan.table_epoch
        attempt_id = plan.attempt_id
        base_version = plan.base_version
        target_version = 0
        group_epoch = 0
        control_present = False
        control_digest = ""
    return RoundDecision(
        rank=rank,
        reorder_rank=reorder_rank,
        broadcast_source=bool(broadcast_source),
        window_bytes=window_bytes,
        tile_bits=tile_bits,
        table_tensor_count=table.tensor_count,
        table_digest=manifest_digest(entries),
        table_geometry_digest=table.get_geometry_digest(),
        plan_encodings=tuple(
            int(plan.encoding_for(spec.tensor_id).value)
            for spec in table.tensors
        ),
        changed_counts=tuple(int(c) for c in plan.changed_counts),
        plan_table_epoch=plan.table_epoch,
        plan_attempt_id=plan.attempt_id,
        plan_base_version=plan.base_version,
        table_epoch=table_epoch,
        attempt_id=attempt_id,
        base_version=base_version,
        target_version=target_version,
        group_epoch=group_epoch,
        control_present=control_present,
        control_digest=control_digest,
    )


def agree_round_decision(
    decision: RoundDecision,
    *,
    group=None,
    world_size: int,
) -> RoundDecision:
    """Collectively compare the decision on every training rank before data.

    Any mismatch or non-unique broadcast source fails on all ranks before a
    control frame or data window is sent.
    """
    if world_size <= 1:
        if decision.local_error:
            raise ProtocolError(
                f"round local validation failed: {decision.local_error}"
            )
        if not decision.broadcast_source or decision.rank != decision.reorder_rank:
            raise ProtocolError(
                "single-rank round must have the reorder rank as broadcast source"
            )
        return decision
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError(
            "distributed round decision agreement requires initialized dist"
        )
    gathered = [None] * world_size
    dist.all_gather_object(gathered, decision, group=group)
    if any(item is None for item in gathered):
        raise ProtocolError("round decision agreement missing rank")
    errors = [
        (item.rank, item.local_error)
        for item in gathered
        if item.local_error
    ]
    if errors:
        raise ProtocolError(
            f"round validation failed before consensus on ranks: {errors}"
        )
    base = gathered[0].canonical()
    for item in gathered[1:]:
        if item.canonical() != base:
            raise ProtocolError(
                "round decision mismatch across training ranks "
                f"(rank {decision.rank} disagreed on plan, window, control, "
                "table geometry or local validation)"
            )
    sources = [item for item in gathered if item.broadcast_source]
    if len(sources) != 1:
        raise ProtocolError(
            f"round must have exactly one broadcast source, got "
            f"{len(sources)}"
        )
    if sources[0].rank != sources[0].reorder_rank:
        raise ProtocolError(
            "broadcast source rank must equal reorder rank "
            f"({sources[0].rank} != {sources[0].reorder_rank})"
        )
    return gathered[decision.rank] if decision.rank < len(gathered) else decision


def local_round_decision_error(
    decision: RoundDecision,
    *,
    table: ContributionTable,
    plan: Plan,
    source: StreamingBitmapSource,
    control: Optional[RoundControl],
) -> str:
    """Return a deterministic local validation error string (empty if ok)."""
    try:
        entries = _table_manifest_entries(table)
        if decision.table_tensor_count != len(entries):
            return "round decision tensor count mismatch"
        if decision.table_digest != manifest_digest(entries):
            return "round decision table manifest digest mismatch"
        if decision.table_geometry_digest != table.get_geometry_digest():
            return "round decision table geometry digest mismatch"
        expected_encodings = tuple(
            int(plan.encoding_for(spec.tensor_id).value)
            for spec in table.tensors
        )
        if decision.plan_encodings != expected_encodings:
            return "round decision plan encodings mismatch"
        if decision.changed_counts != tuple(int(c) for c in plan.changed_counts):
            return "round decision changed counts mismatch"
        if decision.plan_table_epoch != plan.table_epoch:
            return "round decision plan table_epoch mismatch"
        if decision.plan_attempt_id != plan.attempt_id:
            return "round decision plan attempt_id mismatch"
        if decision.plan_base_version != plan.base_version:
            return "round decision plan base_version mismatch"
        if (
            decision.rank != source.rank
            or decision.reorder_rank != source.reorder_rank
            or decision.window_bytes != source.window_bytes
            or decision.tile_bits != source.tile_bits
        ):
            return "round decision source parameters mismatch"
        # Source and packer must share the same plan/table/window decision.
        if getattr(source, "plan", None) is not plan:
            src_plan = getattr(source, "plan", None)
            if src_plan is None:
                return "source has no plan"
            src_enc = tuple(
                int(src_plan.encoding_for(spec.tensor_id).value)
                for spec in table.tensors
            )
            if (
                src_enc != expected_encodings
                or tuple(int(c) for c in src_plan.changed_counts)
                != tuple(int(c) for c in plan.changed_counts)
                or src_plan.table_epoch != plan.table_epoch
                or src_plan.attempt_id != plan.attempt_id
                or src_plan.base_version != plan.base_version
            ):
                return "source.plan differs from packer plan"
        src_table = getattr(source, "table", None)
        if src_table is not None and src_table.get_geometry_digest() != table.get_geometry_digest():
            return "source.table geometry differs from packer table"
        expected_ids = [
            spec.tensor_id
            for spec in table.tensors
            if spec.countable
            and is_delta(plan.encoding_for(spec.tensor_id))
        ]
        if getattr(source, "delta_tensor_ids", ()) != tuple(expected_ids):
            return "source DELTA tensor order differs from plan"
        if decision.broadcast_source != source.is_reorder_rank:
            return "broadcast source must be the reorder rank"
        if control is None:
            if decision.control_present:
                return "control frame present on only some ranks"
            return ""
        if not decision.control_present:
            return "control frame missing on this rank"
        if decision.control_digest != _control_fingerprint(control):
            return "round decision control fingerprint mismatch"
        if control.sync_mode is SyncMode.FULL:
            if tuple(int(e.value) for e in plan.encodings) != tuple(
                int(TensorEncoding.FULL.value) for _ in table.tensors
            ):
                return "FULL control requires every tensor planned FULL"
            if control.table_epoch != plan.table_epoch:
                return "control table_epoch != plan table_epoch"
            if control.attempt_id != plan.attempt_id:
                return "control attempt_id != plan attempt_id"
            if control.base_version != plan.base_version:
                return "control base_version != plan base_version"
            if control.tensor_count != len(entries):
                return "control tensor_count differs from table"
            if control.manifest_digest != manifest_digest(entries):
                return "control manifest_digest differs from table manifest digest"
            validate_manifest_entries(control.manifest)
            if tuple(control.manifest) != entries:
                return "control manifest differs from table manifest"
            return ""
        if control.sync_mode is not SyncMode.DELTA:
            return "streaming pack requires a FULL or DELTA control frame"
        if not control.delta_enabled:
            return "streaming pack requires delta_enabled=True"
        if control.table_epoch != plan.table_epoch:
            return "control table_epoch != plan table_epoch"
        if control.attempt_id != plan.attempt_id:
            return "control attempt_id != plan attempt_id"
        if control.base_version != plan.base_version:
            return "control base_version != plan base_version"
        if tuple(int(e.value) for e in control.plan_encodings()) != expected_encodings:
            return "control plan bytes differ from local plan"
        if control.tensor_count != len(entries):
            return "control tensor_count differs from table"
        if control.manifest_digest != manifest_digest(entries):
            return "control manifest_digest differs from table manifest digest"
        if control.manifest:
            validate_manifest_entries(control.manifest)
            if tuple(control.manifest) != entries:
                return "control manifest differs from table manifest"
        return ""
    except Exception as exc:  # local validation must not abort before vote
        return f"{type(exc).__name__}: {exc}"


def validate_local_round_decision(
    decision: RoundDecision,
    *,
    table: ContributionTable,
    plan: Plan,
    source: StreamingBitmapSource,
    control: Optional[RoundControl],
) -> None:
    error = local_round_decision_error(
        decision,
        table=table,
        plan=plan,
        source=source,
        control=control,
    )
    if error:
        raise ProtocolError(error)


@dataclass
class PackStats:
    skip_tensors: int = 0
    full_tensors: int = 0
    delta_tensors: int = 0
    delta_index_tensors: int = 0
    full_bytes: int = 0
    delta_bitmap_bytes: int = 0
    delta_index_bytes: int = 0
    delta_value_bytes: int = 0

    @property
    def delta_payload_bytes(self) -> int:
        return (
            self.delta_bitmap_bytes + self.delta_index_bytes + self.delta_value_bytes
        )

    @property
    def total_payload_bytes(self) -> int:
        return self.full_bytes + self.delta_payload_bytes


class StreamingWeightPacker:
    """Pack full/delta tensors while advancing streaming reorder on all ranks.

    Before any control frame or data window, all training ranks compare one
    canonical :class:`RoundDecision` (plan, window/tile, round identity,
    manifest digest, control fingerprint and unique broadcast-source mapping).
    The source and packer then share that admitted decision.  The export stream
    must match the complete table manifest in order with exact dtype, and a
    successful end frame is only sent after complete consumption.
    """

    def __init__(
        self,
        table: ContributionTable,
        plan: Plan,
        source: StreamingBitmapSource,
        sender,
        *,
        broadcast_source: bool,
        control=None,
    ) -> None:
        self.table = table
        self.plan = plan
        self.source = source
        self.sender = sender
        self.broadcast_source = broadcast_source
        self.control = control
        self.decision: Optional[RoundDecision] = None
        self.segment_seconds: dict[str, float] = {}
        self._name_to_id = {spec.hf_name: spec.tensor_id for spec in table.tensors}

    def _admit_round(self) -> RoundDecision:
        try:
            local_decision = build_round_decision(
                self.table,
                self.plan,
                rank=self.source.rank,
                reorder_rank=self.source.reorder_rank,
                broadcast_source=self.broadcast_source,
                window_bytes=self.source.window_bytes,
                tile_bits=self.source.tile_bits,
                control=self.control,
            )
            local_error = local_round_decision_error(
                local_decision,
                table=self.table,
                plan=self.plan,
                source=self.source,
                control=self.control,
            )
            vote = replace(local_decision, local_error=local_error)
        except Exception as exc:
            logger.exception(
                "failed to build/validate local round decision; participating "
                "in consensus with an error vote"
            )
            vote = RoundDecision.failure(
                self.source.rank, f"{type(exc).__name__}: {exc}"
            )
        agreed = agree_round_decision(
            vote,
            group=self.source.group,
            world_size=self.source.world_size,
        )
        if agreed.local_error:
            raise ProtocolError(
                f"round local validation failed on rank {self.source.rank}: "
                f"{agreed.local_error}"
            )
        self.source.bind_decision(agreed)
        self.decision = agreed
        return agreed

    def run(self, exported_weights: Iterable[tuple[str, torch.Tensor]]) -> PackStats:
        self.segment_seconds = {}
        admit_start = time.perf_counter()
        self._admit_round()
        self.segment_seconds["delta_decision"] = time.perf_counter() - admit_start
        pack_seconds = 0.0
        export_seconds = 0.0
        stats = PackStats()
        round_started = False
        mismatch_flag: Optional[torch.Tensor] = None
        exporter = iter(exported_weights)
        try:
            if self.control is not None:
                self.sender.broadcast_round_control(self.control)
                round_started = True
            specs = list(self.table.tensors)
            position = 0
            while True:
                export_start = time.perf_counter()
                try:
                    name, tensor = next(exporter)
                    if precise_timing_enabled() and torch.cuda.is_available():
                        torch.cuda.synchronize()
                except StopIteration:
                    export_seconds += time.perf_counter() - export_start
                    break
                export_seconds += time.perf_counter() - export_start
                if position >= len(specs):
                    raise PlanMismatchError(
                        f"export yielded extra tensor {name!r} after the "
                        f"{len(specs)}-entry manifest"
                    )
                spec = specs[position]
                if name != spec.hf_name:
                    raise PlanMismatchError(
                        f"export order mismatch at position {position}: "
                        f"expected {spec.hf_name!r}, got {name!r}"
                    )
                if tuple(tensor.shape) != spec.shape:
                    raise PlanMismatchError(
                        f"exported tensor {name!r} shape {tuple(tensor.shape)} != "
                        f"table shape {spec.shape}"
                    )
                if tensor.dtype != spec.dtype:
                    raise PlanMismatchError(
                        f"exported tensor {name!r} dtype {tensor.dtype} != "
                        f"table dtype {spec.dtype}"
                    )
                tensor_id = spec.tensor_id
                encoding = self.plan.encoding_for(tensor_id)
                position += 1
                if encoding is TensorEncoding.SKIP:
                    stats.skip_tensors += 1
                    continue
                if encoding is TensorEncoding.FULL:
                    stats.full_tensors += 1
                    stats.full_bytes += tensor.numel() * tensor.element_size()
                    if self.broadcast_source:
                        self.sender.send_full(
                            tensor_id=tensor_id, name=name, tensor=tensor
                        )
                    continue
                if not is_delta(encoding):
                    raise PlanMismatchError(
                        f"unsupported plan encoding {encoding!r} for tensor {tensor_id}"
                    )
                reorder_start = time.perf_counter()
                packed_bitmap = self.source.bitmap_for(tensor_id)
                self.segment_seconds["delta_reorder"] = (
                    self.segment_seconds.get("delta_reorder", 0.0)
                    + (time.perf_counter() - reorder_start)
                )
                if not self.broadcast_source:
                    continue
                if packed_bitmap is None:
                    raise RuntimeError(
                        "broadcast source did not receive a bitmap from reorder"
                    )
                expected_bytes = bitmap.packed_bytes(spec.numel)
                if (
                    packed_bitmap.dtype != torch.uint8
                    or packed_bitmap.numel() != expected_bytes
                ):
                    raise PlanMismatchError(
                        f"tensor {tensor_id} bitmap has {packed_bitmap.numel()} bytes "
                        f"of dtype {packed_bitmap.dtype}, expected {expected_bytes} uint8 bytes"
                    )
                expected = int(self.plan.changed_counts[tensor_id])
                observed_device = bitmap.popcount_device(packed_bitmap, spec.numel)
                tail_bad_device = bitmap.tail_is_zero_device(
                    packed_bitmap, spec.numel
                )
                count_bad = (observed_device != expected).to(torch.int64)
                tensor_bad = count_bad + tail_bad_device
                if mismatch_flag is None:
                    mismatch_flag = tensor_bad
                else:
                    mismatch_flag = mismatch_flag + tensor_bad
                pack_start = time.perf_counter()
                direct_send = getattr(self.sender, "send_delta_inplace", None)
                if encoding is TensorEncoding.DELTA_INDEX and not callable(direct_send):
                    raise PlanMismatchError(
                        f"tensor {tensor_id} planned DELTA_INDEX but sender has no "
                        "send_delta_inplace"
                    )
                if callable(direct_send):
                    send_kwargs = dict(
                        tensor_id=tensor_id,
                        name=name,
                        tensor=tensor,
                        packed_bitmap=packed_bitmap,
                        value_count=expected,
                    )
                    if encoding is TensorEncoding.DELTA_INDEX:
                        send_kwargs["encoding"] = encoding
                    direct_send(**send_kwargs)
                else:
                    values = _select_changed_values(
                        tensor, packed_bitmap, spec.numel, expected
                    )
                    self.sender.send_delta(
                        tensor_id=tensor_id,
                        name=name,
                        tensor=tensor,
                        packed_bitmap=packed_bitmap,
                        values=values,
                    )
                    del values
                pack_seconds += time.perf_counter() - pack_start
                stats.delta_tensors += 1
                if encoding is TensorEncoding.DELTA_INDEX:
                    stats.delta_index_tensors += 1
                    stats.delta_index_bytes += expected * index_width(spec.numel)
                else:
                    stats.delta_bitmap_bytes += packed_bitmap.numel()
                stats.delta_value_bytes += expected * tensor.element_size()
                del packed_bitmap
            if position != len(specs):
                missing = [spec.hf_name for spec in specs[position:]]
                raise PlanMismatchError(
                    f"export ended after {position} of {len(specs)} tensors; "
                    f"missing {missing}"
                )
            self.source.finish()
            self.segment_seconds["delta_gather"] = float(
                getattr(self.source, "gather_seconds", 0.0)
            )
            self.segment_seconds["delta_pack"] = pack_seconds
            self.segment_seconds["send_export"] = export_seconds
            # Validate accumulated device-side mismatch flags with one host read
            # before emitting the end frame; a mismatch aborts the round so the
            # receiver never commits.
            if mismatch_flag is not None and int(mismatch_flag.item()) != 0:
                raise PlanMismatchError(
                    "popcount mismatch or non-zero bitmap tail padding before end frame"
                )
            # Every sender rank ends its local round; only the broadcast
            # source's channel send_end emits a wire end frame.
            self.sender.send_end()
            return stats
        except Exception as exc:
            if round_started or self.control is not None:
                if hasattr(self.sender, "send_abort"):
                    try:
                        self.sender.send_abort(f"{type(exc).__name__}: {exc}")
                    except Exception as cleanup_exc:
                        logger.exception(
                            "failed to send abort frame; marking channel dirty "
                            "(cleanup error: %s)",
                            cleanup_exc,
                        )
                        if hasattr(self.sender, "mark_dirty"):
                            try:
                                self.sender.mark_dirty(str(cleanup_exc))
                            except Exception:
                                logger.exception(
                                    "failed to mark channel dirty after cleanup error"
                                )
                        else:
                            try:
                                self.sender._dirty = True
                            except Exception:
                                logger.exception(
                                    "failed to mark channel dirty after cleanup error"
                                )
            raise
