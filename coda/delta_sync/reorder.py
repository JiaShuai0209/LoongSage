"""Windowed streaming reorder of packed shard bitmaps into HF output bitmaps."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Mapping, Optional

import torch
import torch.distributed as dist

from coda.delta_sync import bitmap
from coda.delta_sync.contribution import ContributionTable

DEFAULT_WINDOW_BYTES = 64 * 1024 * 1024
DEFAULT_TILE_BITS = 1 << 15


@dataclass(frozen=True, slots=True)
class WindowBlock:
    rank: int
    tensor_id: int
    local_bit_offset: int
    hf_bit_offset: int
    bit_length: int


@dataclass(frozen=True, slots=True)
class Window:
    blocks: tuple[WindowBlock, ...]

    def rank_bits(self) -> dict[int, int]:
        totals: dict[int, int] = {}
        for block in self.blocks:
            totals[block.rank] = totals.get(block.rank, 0) + block.bit_length
        return totals

    def rank_payload_bytes(self) -> dict[int, int]:
        return {rank: bitmap.packed_bytes(bits) for rank, bits in self.rank_bits().items()}

    def payload_bytes(self) -> int:
        return sum(self.rank_payload_bytes().values())


def plan_windows(
    table: ContributionTable,
    *,
    window_bytes: int = DEFAULT_WINDOW_BYTES,
) -> tuple[Window, ...]:
    """Pack table contribution blocks into byte-bounded windows in table order."""
    if window_bytes <= 0:
        raise ValueError("window_bytes must be positive")
    windows: list[Window] = []
    current_blocks: list[WindowBlock] = []
    current_rank_bits: dict[int, int] = {}

    def payload_bytes(bits: Mapping[int, int]) -> int:
        return sum(bitmap.packed_bytes(count) for count in bits.values() if count > 0)

    def flush() -> None:
        nonlocal current_blocks, current_rank_bits
        if current_blocks:
            windows.append(Window(blocks=tuple(current_blocks)))
        current_blocks = []
        current_rank_bits = {}

    for tensor_id in range(table.tensor_count):
        if not table.tensor(tensor_id).countable:
            continue
        for rank, local_offset, hf_offset, length in table.iter_contiguous_blocks(
            tensor_id
        ):
            remaining = length
            while remaining > 0:
                cur_rank = current_rank_bits.get(rank, 0)
                other_bytes = payload_bytes(
                    {r: b for r, b in current_rank_bits.items() if r != rank}
                )
                capacity = window_bytes - other_bytes
                if capacity <= 0:
                    if not current_blocks:
                        raise ValueError("window_bytes too small for one rank payload")
                    flush()
                    continue
                fit_bits = min(remaining, capacity * 8 - cur_rank)
                if fit_bits <= 0:
                    if not current_blocks:
                        raise ValueError("window_bytes too small for one rank payload")
                    flush()
                    continue
                current_blocks.append(
                    WindowBlock(
                        rank=rank,
                        tensor_id=tensor_id,
                        local_bit_offset=local_offset,
                        hf_bit_offset=hf_offset,
                        bit_length=fit_bits,
                    )
                )
                current_rank_bits[rank] = cur_rank + fit_bits
                local_offset += fit_bits
                hf_offset += fit_bits
                remaining -= fit_bits
                if payload_bytes(current_rank_bits) >= window_bytes:
                    flush()
    flush()
    return tuple(windows)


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
    peak_temp_bytes: int


class PackedBitmapSink:
    """Collects reordered packed HF output bitmaps and popcounts (for tests)."""

    def __init__(self, table: ContributionTable) -> None:
        self.table = table
        self.bitmaps: dict[int, torch.Tensor] = {}
        self.changed_counts: dict[int, int] = {}

    def _ensure(self, tensor_id: int) -> torch.Tensor:
        target = self.bitmaps.get(tensor_id)
        if target is None:
            spec = self.table.tensor(tensor_id)
            target = bitmap.empty_bitmap(spec.numel)
            self.bitmaps[tensor_id] = target
        return target

    def write(
        self,
        tensor_id: int,
        hf_bit_offset: int,
        packed_bits: torch.Tensor,
        bit_length: int,
    ) -> None:
        target = self._ensure(tensor_id)
        bitmap.or_bits(target, hf_bit_offset, packed_bits, bit_length)
        self.changed_counts[tensor_id] = self.changed_counts.get(
            tensor_id, 0
        ) + bitmap.popcount(packed_bits, bit_length)

    def packed_bitmap(self, tensor_id: int) -> torch.Tensor:
        return self._ensure(tensor_id)


def _check_local_range(
    local_bitmap: torch.Tensor, block: WindowBlock
) -> None:
    limit = local_bitmap.numel() * 8
    if block.local_bit_offset < 0:
        raise ValueError("negative local_bit_offset")
    end = block.local_bit_offset + block.bit_length
    if end > limit:
        raise ValueError(
            f"local range [{block.local_bit_offset}, {end}) exceeds local bitmap bits {limit}"
        )


def _extract_window_buffer(
    blocks: tuple[WindowBlock, ...],
    rank: int,
    local_bitmap: torch.Tensor,
    tile_bits: int,
    tracker: _TempTracker,
) -> torch.Tensor:
    rank_blocks = [block for block in blocks if block.rank == rank]
    total_bits = sum(block.bit_length for block in rank_blocks)
    nbytes = bitmap.packed_bytes(total_bits)
    send_buffer = torch.zeros(nbytes, dtype=torch.uint8)
    tracker.acquire(nbytes)
    cursor = 0
    for block in rank_blocks:
        _check_local_range(local_bitmap, block)
        _copy_range(
            local_bitmap,
            block.local_bit_offset,
            send_buffer,
            cursor,
            block.bit_length,
            tile_bits=tile_bits,
            tracker=tracker,
        )
        cursor += block.bit_length
    return send_buffer


def _copy_range(
    src: torch.Tensor,
    src_offset: int,
    dst: torch.Tensor,
    dst_offset: int,
    length: int,
    *,
    tile_bits: int,
    tracker: _TempTracker,
) -> None:
    done = 0
    while done < length:
        chunk = min(tile_bits, length - done)
        nbytes = bitmap.packed_bytes(chunk)
        # Conservative allowance for the intermediate tensors inside extract/or.
        with tracker.hold(8 * nbytes):
            tile = bitmap.extract_bits(src, src_offset + done, chunk)
            bitmap.or_bits(dst, dst_offset + done, tile, chunk)
        done += chunk


def _copy_range_to_sink(
    src: torch.Tensor,
    src_offset: int,
    sink,
    tensor_id: int,
    hf_offset: int,
    length: int,
    *,
    tile_bits: int,
    tracker: _TempTracker,
) -> int:
    """Copy a bit range to ``sink`` tile by tile and return its popcount."""
    done = 0
    changed = 0
    while done < length:
        chunk = min(tile_bits, length - done)
        nbytes = bitmap.packed_bytes(chunk)
        with tracker.hold(8 * nbytes):
            tile = bitmap.extract_bits(src, src_offset + done, chunk)
            changed += bitmap.popcount(tile, chunk)
            sink.write(tensor_id, hf_offset + done, tile, chunk)
        done += chunk
    return changed


def _process_window_blocks(
    window: Window,
    rank: int,
    buffer: torch.Tensor,
    sink,
    tile_bits: int,
    tracker: _TempTracker,
    counts: dict[int, int],
) -> None:
    cursor = 0
    for block in window.blocks:
        if block.rank != rank:
            continue
        counts[block.tensor_id] = counts.get(block.tensor_id, 0) + _copy_range_to_sink(
            buffer,
            cursor,
            sink,
            block.tensor_id,
            block.hf_bit_offset,
            block.bit_length,
            tile_bits=tile_bits,
            tracker=tracker,
        )
        cursor += block.bit_length


def reorder_windows(
    table: ContributionTable,
    windows: tuple[Window, ...],
    rank_bitmaps: Mapping[int, torch.Tensor],
    *,
    sink=None,
    tile_bits: int = DEFAULT_TILE_BITS,
) -> tuple[dict[int, int], ReorderStats]:
    """Single-process windowed reorder into ``sink`` (for tests/simulation)."""
    if tile_bits <= 0:
        raise ValueError("tile_bits must be positive")
    if sink is None:
        sink = PackedBitmapSink(table)
    tracker = _TempTracker()
    counts: dict[int, int] = {}
    total_payload = 0
    max_window_bytes = 0
    for window in windows:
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
                _process_window_blocks(
                    window, rank, buffer, sink, tile_bits, tracker, counts
                )
            finally:
                tracker.release(buffer.numel())
    stats = ReorderStats(
        windows=len(windows),
        total_payload_bytes=total_payload,
        max_window_bytes=max_window_bytes,
        peak_temp_bytes=tracker.peak,
    )
    return counts, stats


def assemble_bitmaps(
    table: ContributionTable,
    rank_bitmaps: Mapping[int, torch.Tensor],
    *,
    window_bytes: int = DEFAULT_WINDOW_BYTES,
    tile_bits: int = DEFAULT_TILE_BITS,
) -> tuple[dict[int, torch.Tensor], dict[int, int]]:
    """Convenience wrapper returning packed HF bitmaps and changed counts."""
    windows = plan_windows(table, window_bytes=window_bytes)
    sink = PackedBitmapSink(table)
    counts, _stats = reorder_windows(
        table, windows, rank_bitmaps, sink=sink, tile_bits=tile_bits
    )
    return sink.bitmaps, counts


def reorder_windows_distributed(
    table: ContributionTable,
    windows: tuple[Window, ...],
    local_bitmap: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    reorder_rank: int = 0,
    group: Optional[dist.ProcessGroup] = None,
    sink=None,
    tile_bits: int = DEFAULT_TILE_BITS,
) -> Optional[tuple[dict[int, int], ReorderStats]]:
    """Variable-length exact gather of each window to ``reorder_rank``.

    Point-to-point ``send``/``recv`` carries exactly ``ceil(rank_bits / 8)``
    bytes per contributor, so no rank pads to the window maximum.  Empty
    contributors skip the transfer and still join the per-window barrier.
    """
    if not (0 <= reorder_rank < world_size):
        raise ValueError(f"invalid reorder_rank {reorder_rank}")
    if not (0 <= rank < world_size):
        raise ValueError(f"invalid rank {rank}")
    if rank == reorder_rank and sink is None:
        sink = PackedBitmapSink(table)
    tracker = _TempTracker()
    counts: dict[int, int] = {}
    total_payload = 0
    max_window_bytes = 0
    for window in windows:
        payload_by_rank = window.rank_payload_bytes()
        total_payload += window.payload_bytes()
        max_window_bytes = max(max_window_bytes, window.payload_bytes())
        if rank != reorder_rank:
            if payload_by_rank.get(rank, 0) > 0:
                send_buffer = _extract_window_buffer(
                    window.blocks, rank, local_bitmap, tile_bits, tracker
                )
                try:
                    dist.send(send_buffer, dst=reorder_rank, group=group)
                finally:
                    tracker.release(send_buffer.numel())
        else:
            for sender_rank in sorted(payload_by_rank):
                nbytes = payload_by_rank[sender_rank]
                if nbytes == 0:
                    continue
                if sender_rank == rank:
                    buffer = _extract_window_buffer(
                        window.blocks, rank, local_bitmap, tile_bits, tracker
                    )
                else:
                    buffer = torch.zeros(nbytes, dtype=torch.uint8)
                    tracker.acquire(nbytes)
                    dist.recv(buffer, src=sender_rank, group=group)
                try:
                    _process_window_blocks(
                        window, sender_rank, buffer, sink, tile_bits, tracker, counts
                    )
                finally:
                    tracker.release(buffer.numel())
        if dist.is_available() and dist.is_initialized():
            dist.barrier(group=group)
    if rank != reorder_rank:
        return None
    stats = ReorderStats(
        windows=len(windows),
        total_payload_bytes=total_payload,
        max_window_bytes=max_window_bytes,
        peak_temp_bytes=tracker.peak,
    )
    return counts, stats
