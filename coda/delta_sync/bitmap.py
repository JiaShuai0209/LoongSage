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
    if bit_length == 0:
        return torch.empty(0, dtype=torch.bool, device=packed.device)
    bytes_needed = packed_bytes(bit_length)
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
    if bit_offset < 0 or bit_length < 0:
        raise ValueError(f"negative bit range: offset={bit_offset}, length={bit_length}")
    out_bytes = packed_bytes(bit_length)
    if out_bytes == 0:
        return torch.empty(0, dtype=torch.uint8, device=src.device)

    byte_offset = bit_offset // 8
    shift = bit_offset % 8
    needed_src = (shift + bit_length + 7) // 8
    data = torch.zeros(needed_src + 1, dtype=torch.uint8, device=src.device)
    end = min(byte_offset + needed_src, src.numel())
    if byte_offset < end:
        data[: end - byte_offset] = src[byte_offset:end]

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
    if bit_offset < 0 or bit_length < 0:
        raise ValueError(f"negative bit range: offset={bit_offset}, length={bit_length}")
    if bit_length == 0:
        return
    src_bytes = packed_bytes(bit_length)
    src_view = src[:src_bytes].clone()
    _mask_tail_bits(src_view, bit_length)
    byte_offset = bit_offset // 8
    shift = bit_offset % 8
    if byte_offset >= dst.numel():
        raise ValueError(f"write starts past destination: byte_offset={byte_offset}")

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


def popcount(packed: torch.Tensor, bit_length: int) -> int:
    """Count set bits among the first ``bit_length`` bits of ``packed``."""
    if bit_length <= 0:
        return 0
    bytes_needed = packed_bytes(bit_length)
    buf = packed[:bytes_needed]
    if buf.numel() != bytes_needed:
        padded = torch.zeros(bytes_needed, dtype=torch.uint8, device=packed.device)
        padded[: buf.numel()] = buf
        buf = padded
    else:
        buf = buf.clone()
    _mask_tail_bits(buf, bit_length)
    table = _POPCOUNT_TABLE.to(packed.device)
    return int(table[buf.long()].sum().item())


def tail_is_zero(packed: torch.Tensor, bit_length: int) -> bool:
    """Whether unused high bits of the last byte are zero."""
    if bit_length == 0:
        return True
    remainder = bit_length % 8
    if remainder == 0:
        return True
    if packed.numel() < packed_bytes(bit_length):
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
    total = 0
    done = 0
    while done < bit_length:
        chunk = min(tile_bits, bit_length - done)
        total += popcount(extract_bits(packed, bit_offset + done, chunk), chunk)
        done += chunk
    return total
