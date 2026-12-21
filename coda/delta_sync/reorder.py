"""Windowed streaming reorder of packed shard bitmaps into HF output bitmaps."""

from __future__ import annotations

from contextlib import contextmanager
import time
from dataclasses import dataclass
from typing import Iterable, Iterator, Mapping, Optional

import torch
import torch.distributed as dist

from coda.delta_sync import bitmap, kernels
from coda.delta_sync.contribution import (
    ContributionTable,
    iter_local_contiguous_chunks,
    split_local_contiguous_box,
)
from coda.delta_sync.plan import Plan
from coda.delta_sync.types import TensorEncoding, is_delta

DEFAULT_WINDOW_BYTES = 64 * 1024 * 1024
DEFAULT_TILE_BITS = 1 << 15


@dataclass(frozen=True, slots=True)
class WindowBox:
    """A multidimensional box whose local layout is row-major contiguous."""

    rank: int
    tensor_id: int
    local_bit_offset: int
    hf_bit_offset: int
    dims: tuple[int, ...]
    hf_strides: tuple[int, ...]

    @property
    def bit_length(self) -> int:
        value = 1
        for dim in self.dims:
            value *= dim
        return value


@dataclass(frozen=True, slots=True)
class Window:
    blocks: tuple[WindowBox, ...]

    def rank_bits(self) -> dict[int, int]:
        totals: dict[int, int] = {}
        for block in self.blocks:
            totals[block.rank] = totals.get(block.rank, 0) + block.bit_length
        return totals

    def rank_payload_bytes(self) -> dict[int, int]:
        return {
            rank: bitmap.packed_bytes(bits) for rank, bits in self.rank_bits().items()
        }

    def payload_bytes(self) -> int:
        return sum(self.rank_payload_bytes().values())


def _payload_bytes(bits: Mapping[int, int]) -> int:
    return sum(bitmap.packed_bytes(count) for count in bits.values() if count > 0)


def _max_fit_bits(current_bits: Mapping[int, int], rank: int, window_bytes: int) -> int:
    other_bytes = sum(
        bitmap.packed_bytes(bits)
        for r, bits in current_bits.items()
        if r != rank and bits > 0
    )
    if other_bytes >= window_bytes:
        return 0
    capacity = window_bytes - other_bytes
    current = current_bits.get(rank, 0)
    max_bits = capacity * 8 - current
    return max_bits if max_bits > 0 else 0


class WindowPlan:
    """Lazy iterable of byte-bounded windows for the DELTA tensors of a plan."""

    def __init__(
        self,
        table: ContributionTable,
        plan: Plan,
        *,
        window_bytes: int = DEFAULT_WINDOW_BYTES,
    ) -> None:
        if window_bytes <= 0:
            raise ValueError("window_bytes must be positive")
        if len(plan.encodings) != table.tensor_count:
            raise ValueError("plan tensor count does not match table")
        self.table = table
        self.plan = plan
        self.window_bytes = window_bytes

    def __iter__(self) -> Iterator[Window]:
        return self._generate()

    def _delta_tensor_ids(self) -> list[int]:
        return [
            spec.tensor_id
            for spec in self.table.tensors
            if spec.countable
            and is_delta(self.plan.encoding_for(spec.tensor_id))
        ]

    def _generate(self) -> Iterator[Window]:
        return _iter_plan_windows(
            self.table,
            self.plan,
            self.window_bytes,
            self._delta_tensor_ids(),
        )


def _iter_plan_windows(
    table: ContributionTable,
    plan: Plan,
    window_bytes: int,
    tensor_ids: Iterable[int],
) -> Iterator[Window]:
    current_blocks: list[WindowBox] = []
    current_bits: dict[int, int] = {}

    def flush_blocks() -> Optional[Window]:
        nonlocal current_blocks, current_bits
        if not current_blocks:
            return None
        window = Window(blocks=tuple(current_blocks))
        current_blocks = []
        current_bits = {}
        return window

    for tensor_id in tensor_ids:
        spec = table.tensor(tensor_id)
        if spec.numel == 0:
            continue
        for region in table.regions_for(tensor_id):
            for chunk in iter_local_contiguous_chunks(region):
                total_bits = chunk.bit_length
                if total_bits <= 0:
                    continue
                consumed = 0
                while consumed < total_bits:
                    fit = _max_fit_bits(current_bits, chunk.rank, window_bytes)
                    if fit <= 0:
                        flushed = flush_blocks()
                        if flushed is not None:
                            yield flushed
                        continue
                    take = min(total_bits - consumed, fit)
                    pieces = split_local_contiguous_box(
                        rank=chunk.rank,
                        local_bit_offset=chunk.local_bit_offset,
                        hf_bit_offset=chunk.hf_bit_offset,
                        dims=chunk.dims,
                        hf_strides=chunk.hf_strides,
                        start=consumed,
                        length=take,
                    )
                    for piece in pieces:
                        current_blocks.append(
                            WindowBox(
                                rank=chunk.rank,
                                tensor_id=tensor_id,
                                local_bit_offset=piece.local_bit_offset,
                                hf_bit_offset=piece.hf_bit_offset,
                                dims=piece.dims,
                                hf_strides=piece.hf_strides,
                            )
                        )
                    current_bits[chunk.rank] = (
                        current_bits.get(chunk.rank, 0) + take
                    )
                    consumed += take
                    if _payload_bytes(current_bits) >= window_bytes:
                        flushed = flush_blocks()
                        if flushed is not None:
                            yield flushed
    flushed = flush_blocks()
    if flushed is not None:
        yield flushed


def plan_windows(
    table: ContributionTable,
    plan: Plan,
    *,
    window_bytes: int = DEFAULT_WINDOW_BYTES,
) -> WindowPlan:
    """Create a lazy window plan containing only DELTA output tensors."""
    return WindowPlan(table, plan, window_bytes=window_bytes)


def plan_tensor_windows(
    table: ContributionTable,
    plan: Plan,
    tensor_id: int,
    *,
    window_bytes: int = DEFAULT_WINDOW_BYTES,
) -> Iterator[Window]:
    """Lazy byte-bounded windows for one DELTA tensor, in deterministic order.

    Streaming pack consumes one output tensor at a time; no window spans two
    output tensors, so only one output bitmap plus one window is resident.
    """
    if window_bytes <= 0:
        raise ValueError("window_bytes must be positive")
    if len(plan.encodings) != table.tensor_count:
        raise ValueError("plan tensor count does not match table")
    spec = table.tensor(tensor_id)
    if not spec.countable or not is_delta(plan.encoding_for(tensor_id)):
        raise ValueError(
            f"tensor {tensor_id} is not a countable DELTA output in this plan"
        )
    return _iter_plan_windows(table, plan, window_bytes, (tensor_id,))


class _TempTracker:
    def __init__(self) -> None:
        self.current = 0
        self.peak = 0

    def acquire(self, nbytes: int) -> None:
        self.current += nbytes
        self.peak = max(self.peak, self.current)

    def release(self, nbytes: int) -> None:
        self.current -= nbytes
        assert self.current >= 0

    @contextmanager
    def hold(self, nbytes: int) -> Iterator[None]:
        self.acquire(nbytes)
        try:
            yield
        finally:
            self.release(nbytes)


@dataclass(frozen=True, slots=True)
class ReorderStats:
    windows: int
    total_payload_bytes: int
    max_window_bytes: int
    modeled_peak_temp_bytes: int


class PackedBitmapSink:
    """Test/prototype sink writing unpacked HF masks through ``as_strided``.

    TEST USE ONLY: this sink materializes one dense bool mask per DELTA tensor
    in ``self.masks`` (about one byte per model element).  Production callers
    must supply a streaming bucket-filling sink explicitly.
    """

    def __init__(
        self, table: ContributionTable, device: Optional[torch.device] = None
    ) -> None:
        self.table = table
        self.device = device or torch.device("cpu")
        self.masks: dict[int, torch.Tensor] = {}

    def _ensure(self, tensor_id: int) -> torch.Tensor:
        mask = self.masks.get(tensor_id)
        if mask is None:
            spec = self.table.tensor(tensor_id)
            mask = torch.zeros(spec.numel, dtype=torch.bool, device=self.device)
            self.masks[tensor_id] = mask
        return mask

    def write_box(
        self,
        tensor_id: int,
        hf_bit_offset: int,
        dims: tuple[int, ...],
        hf_strides: tuple[int, ...],
        values: torch.Tensor,
    ) -> None:
        spec = self.table.tensor(tensor_id)
        bit_length = 1
        for dim in dims:
            bit_length *= dim
        if values.numel() != bit_length:
            raise ValueError(
                f"box has {bit_length} bits, got {values.numel()} values"
            )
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
        mask = self._ensure(tensor_id)
        view = torch.as_strided(
            mask,
            size=tuple(dims),
            stride=tuple(hf_strides),
            storage_offset=hf_bit_offset,
        )
        view.copy_(
            values.to(device=mask.device, dtype=torch.bool).reshape(tuple(dims))
        )

    def packed_bitmap(self, tensor_id: int) -> torch.Tensor:
        return bitmap.pack_bools(self._ensure(tensor_id))


def _copy_segment_into(
    src: torch.Tensor,
    src_offset: int,
    dst: torch.Tensor,
    dst_offset: int,
    bit_length: int,
    tracker: _TempTracker,
) -> None:
    """Copy one whole bit segment, zero-temp on Triton and modeled on torch."""
    if bit_length <= 0:
        return
    if kernels.copy_bits_into_applicable(src, dst):
        bitmap.copy_bits_into(src, src_offset, dst, dst_offset, bit_length)
        return
    nbytes = bitmap.packed_bytes(bit_length)
    with tracker.hold(12 * nbytes):
        bitmap.copy_bits_into(src, src_offset, dst, dst_offset, bit_length)


def _extract_window_buffer(
    blocks: tuple[WindowBox, ...],
    rank: int,
    local_bitmap: torch.Tensor,
    tile_bits: int,
    tracker: _TempTracker,
) -> torch.Tensor:
    del tile_bits  # API compatibility; segments are copied whole
    rank_blocks = [block for block in blocks if block.rank == rank]
    total_bits = sum(block.bit_length for block in rank_blocks)
    nbytes = bitmap.packed_bytes(total_bits)
    buffer = torch.zeros(nbytes, dtype=torch.uint8, device=local_bitmap.device)
    tracker.acquire(nbytes)
    cursor = 0
    for block in rank_blocks:
        end = block.local_bit_offset + block.bit_length
        if block.local_bit_offset < 0 or end > local_bitmap.numel() * 8:
            raise ValueError(
                f"local range [{block.local_bit_offset}, {end}) exceeds local "
                f"bitmap capacity {local_bitmap.numel() * 8} bits"
            )
        _copy_segment_into(
            local_bitmap,
            block.local_bit_offset,
            buffer,
            cursor,
            block.bit_length,
            tracker,
        )
        cursor += block.bit_length
    return buffer


class _DeviceCounts:
    """Accumulate per-tensor changed counts on device; sync once."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._values: dict[int, torch.Tensor] = {}

    def add(self, tensor_id: int, value: torch.Tensor) -> None:
        value = value.to(device=self.device, dtype=torch.int64)
        current = self._values.get(tensor_id)
        if current is None:
            self._values[tensor_id] = value.clone()
        else:
            self._values[tensor_id] = current + value

    def sync_into(self, out: dict[int, int]) -> None:
        if not self._values:
            return
        tensor_ids = sorted(self._values)
        stacked = torch.stack([self._values[tid] for tid in tensor_ids])
        values = stacked.cpu().tolist()
        for tensor_id, value in zip(tensor_ids, values):
            out[tensor_id] = out.get(tensor_id, 0) + int(value)
        self._values.clear()


def _process_window_boxes(
    window: Window,
    rank: int,
    buffer: torch.Tensor,
    sink,
    tile_bits: int,
    tracker: _TempTracker,
    counts: _DeviceCounts,
    scratch: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Write this rank's boxes from ``buffer`` into ``sink``.

    Sinks with ``write_packed_box`` consume each box whole (one bit-copy per
    box, no tile loop); other sinks keep the tile-split ``write_box`` path.
    Returns the (possibly grown) reusable packed scratch buffer.
    """
    cursor = 0
    packed_sink = hasattr(sink, "write_packed_box")
    if packed_sink:
        for box in window.blocks:
            if box.rank != rank:
                continue
            box_bits = box.bit_length
            if box_bits <= 0:
                continue
            nbytes = bitmap.packed_bytes(box_bits)
            if scratch is None or scratch.numel() < nbytes:
                scratch = torch.zeros(
                    nbytes, dtype=torch.uint8, device=buffer.device
                )
            packed = scratch[:nbytes]
            packed.zero_()
            with tracker.hold(nbytes):
                _copy_segment_into(buffer, cursor, packed, 0, box_bits, tracker)
                counts.add(
                    box.tensor_id,
                    bitmap.popcount_device(packed, box_bits),
                )
                sink.write_packed_box(
                    box.tensor_id,
                    box.hf_bit_offset,
                    box.dims,
                    box.hf_strides,
                    packed,
                    box_bits,
                )
            cursor += box_bits
        return scratch

    for box in window.blocks:
        if box.rank != rank:
            continue
        box_bits = box.bit_length
        done = 0
        while done < box_bits:
            chunk = min(tile_bits, box_bits - done)
            pieces = split_local_contiguous_box(
                rank=rank,
                local_bit_offset=0,
                hf_bit_offset=box.hf_bit_offset,
                dims=box.dims,
                hf_strides=box.hf_strides,
                start=done,
                length=chunk,
            )
            piece_offset = 0
            for piece in pieces:
                piece_bits = piece.bit_length
                nbytes = bitmap.packed_bytes(piece_bits)
                with tracker.hold(12 * nbytes + piece_bits):
                    packed = bitmap.extract_bits(
                        buffer, cursor + done + piece_offset, piece_bits
                    )
                    counts.add(
                        box.tensor_id,
                        bitmap.popcount_device(packed, piece_bits),
                    )
                    values = bitmap.unpack_bools(packed, piece_bits)
                    sink.write_box(
                        box.tensor_id,
                        piece.hf_bit_offset,
                        piece.dims,
                        piece.hf_strides,
                        values,
                    )
                piece_offset += piece_bits
            done += chunk
        cursor += box_bits
    return scratch


def _validate_tile_bits(tile_bits: int) -> None:
    if tile_bits <= 0:
        raise ValueError("tile_bits must be positive")


def reorder_windows(
    table: ContributionTable,
    windows: Iterable[Window],
    rank_bitmaps: Mapping[int, torch.Tensor],
    *,
    sink=None,
    tile_bits: int = DEFAULT_TILE_BITS,
) -> tuple[dict[int, int], ReorderStats]:
    """Single-process windowed reorder into ``sink`` (for tests/simulation)."""
    _validate_tile_bits(tile_bits)
    if sink is None:
        device = next(iter(rank_bitmaps.values())).device if rank_bitmaps else None
        sink = PackedBitmapSink(table, device=device)
    tracker = _TempTracker()
    device = (
        next(iter(rank_bitmaps.values())).device if rank_bitmaps else torch.device("cpu")
    )
    count_acc = _DeviceCounts(device)
    counts: dict[int, int] = {}
    total_payload = 0
    max_window_bytes = 0
    window_count = 0
    scratch: Optional[torch.Tensor] = None
    for window in windows:
        window_count += 1
        payload_by_rank = window.rank_payload_bytes()
        total_payload += window.payload_bytes()
        max_window_bytes = max(max_window_bytes, window.payload_bytes())
        for rank in sorted(payload_by_rank):
            if payload_by_rank[rank] == 0:
                continue
            if rank not in rank_bitmaps:
                raise KeyError(f"missing local bitmap for rank {rank}")
            buffer = _extract_window_buffer(
                window.blocks, rank, rank_bitmaps[rank], tile_bits, tracker
            )
            try:
                scratch = _process_window_boxes(
                    window,
                    rank,
                    buffer,
                    sink,
                    tile_bits,
                    tracker,
                    count_acc,
                    scratch=scratch,
                )
            finally:
                tracker.release(buffer.numel())
    count_acc.sync_into(counts)
    stats = ReorderStats(
        windows=window_count,
        total_payload_bytes=total_payload,
        max_window_bytes=max_window_bytes,
        modeled_peak_temp_bytes=tracker.peak,
    )
    return counts, stats


def assemble_bitmaps(
    table: ContributionTable,
    plan: Plan,
    rank_bitmaps: Mapping[int, torch.Tensor],
    *,
    window_bytes: int = DEFAULT_WINDOW_BYTES,
    tile_bits: int = DEFAULT_TILE_BITS,
) -> tuple[dict[int, torch.Tensor], dict[int, int]]:
    """Convenience wrapper returning packed HF bitmaps and changed counts."""
    windows = plan_windows(table, plan, window_bytes=window_bytes)
    device = next(iter(rank_bitmaps.values())).device if rank_bitmaps else None
    sink = PackedBitmapSink(table, device=device)
    counts, _stats = reorder_windows(
        table, windows, rank_bitmaps, sink=sink, tile_bits=tile_bits
    )
    packed = {tid: sink.packed_bitmap(tid) for tid in sink.masks}
    return packed, counts


def _global_peer(group: Optional[dist.ProcessGroup], group_rank: int) -> int:
    if group is None:
        return group_rank
    return dist.get_global_rank(group, group_rank)


class WindowReorderSession:
    """Incremental per-window distributed reorder session.

    ``process_window`` performs the same exact-length P2P gather for one window
    that ``reorder_windows_distributed`` does; callers can interleave window
    processing with export/application. ``finish`` performs the single final
    group barrier and returns the stats on ``reorder_rank``.
    """

    def __init__(
        self,
        *,
        local_bitmap: torch.Tensor,
        rank: int,
        world_size: int,
        reorder_rank: int = 0,
        group: Optional[dist.ProcessGroup] = None,
        sink=None,
        tile_bits: int = DEFAULT_TILE_BITS,
        device: Optional[torch.device] = None,
    ) -> None:
        _validate_tile_bits(tile_bits)
        if not (0 <= reorder_rank < world_size):
            raise ValueError(f"invalid reorder_rank {reorder_rank}")
        if not (0 <= rank < world_size):
            raise ValueError(f"invalid rank {rank}")
        if device is None:
            device = local_bitmap.device
        if rank == reorder_rank and sink is None:
            raise ValueError(
                "reorder_windows_distributed requires an explicit sink on the "
                "reorder rank; PackedBitmapSink is for tests only"
            )
        self.local_bitmap = local_bitmap
        self.rank = rank
        self.world_size = world_size
        self.reorder_rank = reorder_rank
        self.group = group
        self.sink = sink
        self.tile_bits = tile_bits
        self.device = device
        self._tracker = _TempTracker()
        self._scratch: Optional[torch.Tensor] = None
        self._device_counts = _DeviceCounts(device)
        self.counts: dict[int, int] = {}
        self.transfer_seconds = 0.0
        self.sink_seconds = 0.0
        self.total_payload_bytes = 0
        self.max_window_bytes = 0
        self.windows = 0
        self._finished = False

    def process_window(self, window: Window) -> None:
        if self._finished:
            raise RuntimeError("WindowReorderSession already finished")
        self.windows += 1
        tracker = self._tracker
        payload_by_rank = window.rank_payload_bytes()
        self.total_payload_bytes += window.payload_bytes()
        self.max_window_bytes = max(self.max_window_bytes, window.payload_bytes())
        if self.rank != self.reorder_rank:
            if payload_by_rank.get(self.rank, 0) > 0:
                transfer_start = time.perf_counter()
                try:
                    send_buffer = _extract_window_buffer(
                        window.blocks,
                        self.rank,
                        self.local_bitmap,
                        self.tile_bits,
                        tracker,
                    )
                    try:
                        ops = [
                            dist.P2POp(
                                dist.isend,
                                send_buffer,
                                peer=_global_peer(self.group, self.reorder_rank),
                                group=self.group,
                            )
                        ]
                        for request in dist.batch_isend_irecv(ops):
                            request.wait()
                    finally:
                        tracker.release(send_buffer.numel())
                finally:
                    self.transfer_seconds += time.perf_counter() - transfer_start
            return

        recv_start = time.perf_counter()
        try:
            recv_buffers: dict[int, torch.Tensor] = {}
            ops = []
            for sender_rank in sorted(payload_by_rank):
                nbytes = payload_by_rank[sender_rank]
                if nbytes == 0 or sender_rank == self.rank:
                    continue
                buffer = torch.zeros(nbytes, dtype=torch.uint8, device=self.device)
                tracker.acquire(nbytes)
                recv_buffers[sender_rank] = buffer
                ops.append(
                    dist.P2POp(
                        dist.irecv,
                        buffer,
                        peer=_global_peer(self.group, sender_rank),
                        group=self.group,
                    )
                )
            if ops:
                for request in dist.batch_isend_irecv(ops):
                    request.wait()
            local_buffers: dict[int, torch.Tensor] = {}
            if payload_by_rank.get(self.rank, 0) > 0:
                local_buffers[self.rank] = _extract_window_buffer(
                    window.blocks,
                    self.rank,
                    self.local_bitmap,
                    self.tile_bits,
                    tracker,
                )
        finally:
            self.transfer_seconds += time.perf_counter() - recv_start
        sink_start = time.perf_counter()
        try:
            for sender_rank in sorted(payload_by_rank):
                nbytes = payload_by_rank[sender_rank]
                if nbytes == 0:
                    continue
                buffer = (
                    local_buffers[sender_rank]
                    if sender_rank == self.rank
                    else recv_buffers[sender_rank]
                )
                try:
                    self._scratch = _process_window_boxes(
                        window,
                        sender_rank,
                        buffer,
                        self.sink,
                        self.tile_bits,
                        tracker,
                        self._device_counts,
                        scratch=self._scratch,
                    )
                finally:
                    tracker.release(buffer.numel())
        finally:
            self.sink_seconds += time.perf_counter() - sink_start

    def finish(self) -> Optional[tuple[dict[int, int], ReorderStats]]:
        if not self._finished:
            if dist.is_available() and dist.is_initialized():
                dist.barrier(group=self.group)
            self._finished = True
        if self.rank != self.reorder_rank:
            return None
        self._device_counts.sync_into(self.counts)
        stats = ReorderStats(
            windows=self.windows,
            total_payload_bytes=self.total_payload_bytes,
            max_window_bytes=self.max_window_bytes,
            modeled_peak_temp_bytes=self._tracker.peak,
        )
        return self.counts, stats


def reorder_windows_distributed(
    table: ContributionTable,
    windows: Iterable[Window],
    local_bitmap: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    reorder_rank: int = 0,
    group: Optional[dist.ProcessGroup] = None,
    sink=None,
    tile_bits: int = DEFAULT_TILE_BITS,
    device: Optional[torch.device] = None,
) -> Optional[tuple[dict[int, int], ReorderStats]]:
    """Variable-length exact gather of each window to group-local ``reorder_rank``.

    ``rank`` and ``reorder_rank`` are group-local ranks.  Point-to-point peers
    are converted to global ranks for ``P2POp``.  Contributors send exactly
    ``ceil(rank_bits / 8)`` bytes; empty contributors skip the transfer.  All
    transfers in a window are posted together with ``batch_isend_irecv`` and
    there is one final barrier after all windows.

    Precondition for a newly created process group: every member of ``group``
    must participate in at least one full-group collective on that same group
    after creation and before this call (for example the plan all-reduce /
    broadcast used in production, or a group barrier).  PyTorch requires the
    first collective on a fresh group to include all ranks, while an individual
    window below may involve only a subset of peers.  No per-window barrier is
    used.

    An explicit streaming ``sink`` is required on ``reorder_rank``; the
    in-memory ``PackedBitmapSink`` is for tests only.
    """
    session = WindowReorderSession(
        local_bitmap=local_bitmap,
        rank=rank,
        world_size=world_size,
        reorder_rank=reorder_rank,
        group=group,
        sink=sink,
        tile_bits=tile_bits,
        device=device,
    )
    for window in windows:
        session.process_window(window)
    return session.finish()
