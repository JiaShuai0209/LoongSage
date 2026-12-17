"""Bit-packed bitmap primitives.

Every bitmap is a 1-D ``torch.uint8`` tensor with LSB-first packing: bit ``i``
lives in byte ``i // 8`` at bit position ``i % 8``.  Unused high bits of the
last byte are always zero.
"""

from __future__ import annotations

from typing import Optional

import torch

_POPCOUNT_TABLE = torch.tensor(
    [bin(i).count("1") for i in range(256)], dtype=torch.int16
)


def packed_bytes(bit_length: int) -> int:
    """Number of bytes needed to pack ``bit_length`` bits."""
    if bit_length < 0:
        raise ValueError(f"bit_length must be non-negative, got {bit_length}")
    return (bit_length + 7) // 8


def empty_bitmap(bit_length: int, device=None) -> torch.Tensor:
    """Allocate a zeroed bitmap with room for ``bit_length`` bits."""
    return torch.zeros(packed_bytes(bit_length), dtype=torch.uint8, device=device)




def _require_range(tensor: torch.Tensor, bit_offset: int, bit_length: int, name: str) -> None:
    if bit_offset < 0 or bit_length < 0:
        raise ValueError(
            f"{name}: negative bit range offset={bit_offset} length={bit_length}"
        )
    limit = tensor.numel() * 8
    if bit_offset + bit_length > limit:
        raise ValueError(
            f"{name}: bit range [{bit_offset}, {bit_offset + bit_length}) "
            f"exceeds capacity {limit} bits"
        )


def pack_bools(mask: torch.Tensor) -> torch.Tensor:
    """Pack a 1-D boolean mask into LSB-first bytes."""
    flat = mask.reshape(-1)
    bit_length = flat.numel()
    padded_len = packed_bytes(bit_length) * 8
    if padded_len == 0:
        return torch.empty(0, dtype=torch.uint8, device=mask.device)
    padded = torch.zeros(padded_len, dtype=torch.uint8, device=mask.device)
    padded[:bit_length] = flat.to(torch.uint8)
    bits = padded.view(-1, 8).to(torch.int16)
    weights = (1 << torch.arange(8, device=mask.device, dtype=torch.int16))
    return ((bits * weights).sum(dim=1) & 0xFF).to(torch.uint8)


def unpack_bools(packed: torch.Tensor, bit_length: int) -> torch.Tensor:
    """Unpack LSB-first bytes into a 1-D boolean tensor."""
    if bit_length < 0:
        raise ValueError(f"unpack_bools: negative bit_length {bit_length}")
    if bit_length == 0:
        return torch.empty(0, dtype=torch.bool, device=packed.device)
    bytes_needed = packed_bytes(bit_length)
    if packed.numel() < bytes_needed:
        raise ValueError(
            f"unpack_bools: packed bitmap has {packed.numel()} bytes, "
            f"need {bytes_needed} for {bit_length} bits"
        )
    src = packed[:bytes_needed].to(torch.int16)
    shifts = torch.arange(8, device=packed.device, dtype=torch.int16)
    bits = ((src.unsqueeze(1) >> shifts) & 1).reshape(-1)
    return bits[:bit_length].to(torch.bool)


def _mask_tail_bits(packed: torch.Tensor, bit_length: int) -> None:
    remainder = bit_length % 8
    if bit_length > 0 and remainder:
        packed[-1] = packed[-1] & ((1 << remainder) - 1)


def extract_bits(src: torch.Tensor, bit_offset: int, bit_length: int) -> torch.Tensor:
    """Copy ``bit_length`` bits starting at ``bit_offset`` into fresh packed bytes."""
    _require_range(src, bit_offset, bit_length, "extract_bits")
    out_bytes = packed_bytes(bit_length)
    if out_bytes == 0:
        return torch.empty(0, dtype=torch.uint8, device=src.device)

    byte_offset = bit_offset // 8
    shift = bit_offset % 8
    needed_src = (shift + bit_length + 7) // 8
    data = torch.zeros(needed_src + 1, dtype=torch.uint8, device=src.device)
    data[:needed_src] = src[byte_offset : byte_offset + needed_src]

    if shift == 0:
        out = data[:out_bytes].clone()
    else:
        wide = data.to(torch.int16)
        low = wide[:out_bytes] >> shift
        high = ((wide[1 : out_bytes + 1] << (8 - shift)) & 0xFF)
        out = ((low | high) & 0xFF).to(torch.uint8)
    _mask_tail_bits(out, bit_length)
    return out


def or_bits(
    dst: torch.Tensor,
    bit_offset: int,
    src: torch.Tensor,
    bit_length: int,
) -> None:
    """OR ``bit_length`` bits of packed ``src`` into ``dst`` at ``bit_offset``."""
    _require_range(dst, bit_offset, bit_length, "or_bits(dst)")
    if bit_length == 0:
        return
    src_bytes = packed_bytes(bit_length)
    if src.numel() < src_bytes:
        raise ValueError(
            f"or_bits: source bitmap has {src.numel()} bytes, need {src_bytes}"
        )
    src_view = src[:src_bytes].clone()
    _mask_tail_bits(src_view, bit_length)
    byte_offset = bit_offset // 8
    shift = bit_offset % 8

    if shift == 0:
        shifted = src_view
    else:
        wide = torch.zeros(src_bytes + 1, dtype=torch.int16, device=dst.device)
        src_wide = src_view.to(torch.int16)
        wide[:src_bytes] |= (src_wide << shift) & 0xFF
        wide[1:] |= (src_wide >> (8 - shift)) & 0xFF
        shifted = (wide & 0xFF).to(torch.uint8)
    take = min(shifted.numel(), dst.numel() - byte_offset)
    dst[byte_offset : byte_offset + take] |= shifted[:take]


def copy_bits(
    src: torch.Tensor,
    src_bit_offset: int,
    dst: torch.Tensor,
    dst_bit_offset: int,
    bit_length: int,
    *,
    tile_bits: int = 1 << 15,
) -> None:
    """OR a bit range between two packed tensors tile by tile.

    Destinations must be zero wherever bits are copied; overlapping writes are
    intentional ORs only for idempotent retransmission, not for distinct data.
    """
    if tile_bits <= 0:
        raise ValueError("tile_bits must be positive")
    done = 0
    while done < bit_length:
        chunk = min(tile_bits, bit_length - done)
        tile = extract_bits(src, src_bit_offset + done, chunk)
        or_bits(dst, dst_bit_offset + done, tile, chunk)
        done += chunk


def or_bool_mask(
    dst: torch.Tensor,
    bit_offset: int,
    mask: torch.Tensor,
    *,
    tile_bits: int = 1 << 20,
) -> None:
    """OR a boolean mask into a packed bitmap at ``bit_offset``."""
    flat = mask.reshape(-1)
    done = 0
    total = flat.numel()
    while done < total:
        chunk = min(tile_bits, total - done)
        or_bits(dst, bit_offset + done, pack_bools(flat[done : done + chunk]), chunk)
        done += chunk


def popcount_device(packed: torch.Tensor, bit_length: int) -> torch.Tensor:
    """Count set bits as a device scalar tensor (no host synchronization)."""
    if bit_length < 0:
        raise ValueError(f"popcount: negative bit_length {bit_length}")
    if bit_length == 0:
        return torch.zeros((), dtype=torch.int64, device=packed.device)
    bytes_needed = packed_bytes(bit_length)
    if packed.numel() < bytes_needed:
        raise ValueError(
            f"popcount: packed bitmap has {packed.numel()} bytes, "
            f"need {bytes_needed} for {bit_length} bits"
        )
    buf = packed[:bytes_needed].clone()
    _mask_tail_bits(buf, bit_length)
    table = _POPCOUNT_TABLE.to(packed.device).to(torch.int64)
    return table[buf.long()].sum(dtype=torch.int64)


def popcount(packed: torch.Tensor, bit_length: int) -> int:
    """Count set bits among the first ``bit_length`` bits of ``packed``."""
    return int(popcount_device(packed, bit_length).item())


def tail_is_zero(packed: torch.Tensor, bit_length: int) -> bool:
    """Whether unused high bits of the last byte are zero."""
    if bit_length < 0:
        raise ValueError(f"tail_is_zero: negative bit_length {bit_length}")
    if bit_length == 0:
        return True
    if packed.numel() < packed_bytes(bit_length):
        raise ValueError(
            f"tail_is_zero: packed bitmap has {packed.numel()} bytes, "
            f"need {packed_bytes(bit_length)} for {bit_length} bits"
        )
    remainder = bit_length % 8
    if remainder == 0:
        return True
    return bool(((int(packed[packed_bytes(bit_length) - 1]) >> remainder) & 0xFF) == 0)


def popcount_range(
    packed: torch.Tensor,
    bit_offset: int,
    bit_length: int,
    *,
    tile_bits: int = 1 << 20,
) -> int:
    """Count set bits in an arbitrary bit range of a packed bitmap."""
    if tile_bits <= 0:
        raise ValueError("tile_bits must be positive")
    _require_range(packed, bit_offset, bit_length, "popcount_range")
    total = torch.zeros((), dtype=torch.int64, device=packed.device)
    done = 0
    while done < bit_length:
        chunk = min(tile_bits, bit_length - done)
        total = total + popcount_device(
            extract_bits(packed, bit_offset + done, chunk), chunk
        )
        done += chunk
    return int(total.item())


# Chunk size for vectorized range popcounts.  Every temporary tensor inside
# ``popcount_ranges`` is bounded by a constant multiple of this size, so the
# transient memory does not grow with the total bitmap byte length.
_POPCOUNT_CHUNK_BYTES = 4 * 1024 * 1024


def popcount_ranges(
    packed: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Vectorized popcount for many bit ranges in one packed bitmap.

    The bitmap is scanned in fixed-size byte chunks; each chunk builds an
    ``int32`` byte-prefix sum and all intervals are split across chunk
    fragments whose contributions are accumulated.  Peak temporary memory is
    ``O(chunk_bytes + num_intervals)`` and independent of the bitmap length.
    """
    if starts.shape != lengths.shape or starts.dim() != 1:
        raise ValueError("starts and lengths must be 1-D tensors of equal shape")
    device = packed.device
    starts = starts.to(device=device, dtype=torch.int64)
    lengths = lengths.to(device=device, dtype=torch.int64)
    limit = packed.numel() * 8
    if starts.numel() == 0:
        return torch.empty(0, dtype=torch.int64, device=device)
    if bool((starts < 0).any()) or bool((lengths < 0).any()):
        raise ValueError("popcount_ranges: negative starts or lengths")
    ends = starts + lengths
    if bool((ends > limit).any()):
        raise ValueError("popcount_ranges: range exceeds packed bitmap capacity")

    counts = torch.zeros(starts.shape[0], dtype=torch.int64, device=device)
    nonempty = lengths > 0
    if not bool(nonempty.any()):
        return counts
    if packed.numel() == 0:
        return counts

    table = _POPCOUNT_TABLE.to(device=device)
    safe_starts = torch.where(nonempty, starts, torch.zeros_like(starts))
    safe_ends = torch.where(nonempty, ends, safe_starts + 1)
    first_byte_index = safe_starts >> 3
    last_byte_index = (safe_ends - 1) >> 3
    start_bit = safe_starts & 7
    end_bit = (safe_ends - 1) & 7
    mask_first = (0xFF << start_bit) & 0xFF
    mask_last = (torch.ones_like(end_bit) << (end_bit + 1)) - 1
    same_byte = first_byte_index == last_byte_index
    max_byte = packed.numel() - 1
    first_byte = packed[first_byte_index.clamp(0, max_byte)].long()
    last_byte = packed[last_byte_index.clamp(0, max_byte)].long()
    same_mask = mask_first & mask_last
    same_count = table[(first_byte & same_mask).clamp(0, 255)].to(torch.int64)
    first_count = table[(first_byte & mask_first).clamp(0, 255)].to(torch.int64)
    last_count = table[(last_byte & mask_last).clamp(0, 255)].to(torch.int64)
    base_count = torch.where(same_byte, same_count, first_count + last_count)
    counts = torch.where(nonempty, base_count, counts)

    # Whole middle bytes [middle_start, middle_end) are counted with chunked
    # int32 byte-prefix sums.  Only intervals that span a middle range enter
    # this path.
    middle = nonempty & (~same_byte) & (last_byte_index > first_byte_index + 1)
    middle_idx = torch.nonzero(middle, as_tuple=False).squeeze(1)
    if middle_idx.numel() > 0:
        middle_start = first_byte_index[middle_idx] + 1
        middle_end = last_byte_index[middle_idx]
        order = torch.argsort(middle_start)
        sorted_idx = middle_idx[order]
        m0 = middle_start[order]
        m1 = middle_end[order]
        total_bytes = packed.numel()
        chunk_bytes = _POPCOUNT_CHUNK_BYTES
        num_chunks = (total_bytes + chunk_bytes - 1) // chunk_bytes
        chunk_ends = (
            torch.arange(1, num_chunks + 1, dtype=torch.int64, device=device)
            * chunk_bytes
        ).clamp_(max=total_bytes)
        hi_per_chunk = torch.searchsorted(m0, chunk_ends, right=False).tolist()
        for chunk_index in range(num_chunks):
            hi = hi_per_chunk[chunk_index]
            if hi == 0:
                continue
            c0 = chunk_index * chunk_bytes
            c1 = min(total_bytes, c0 + chunk_bytes)
            active_end = m1[:hi] > c0
            if not bool(active_end.any()):
                continue
            active_pos = torch.nonzero(active_end, as_tuple=False).squeeze(1)
            chunk = packed[c0:c1]
            byte_counts = table[chunk.long()].to(torch.int32)
            prefix = torch.zeros(c1 - c0 + 1, dtype=torch.int32, device=device)
            prefix[1:] = torch.cumsum(byte_counts, dim=0, dtype=torch.int32)
            overlap_start = (m0[active_pos].clamp(min=c0) - c0).to(torch.int64)
            overlap_end = (m1[active_pos].clamp(max=c1) - c0).to(torch.int64)
            fragment_counts = (
                prefix[overlap_end] - prefix[overlap_start]
            ).to(torch.int64)
            counts.index_add_(0, sorted_idx[active_pos], fragment_counts)
    return counts
