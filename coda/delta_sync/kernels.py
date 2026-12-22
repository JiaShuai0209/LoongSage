"""GPU kernels for delta-sync bitmap operations with pure-PyTorch references.

Every GPU kernel has a reference implementation used on CPU (and for
comparison on GPU).  All bitmaps use the LSB-first packing documented in
``coda.delta_sync.bitmap``.
"""

from __future__ import annotations

import torch

from coda.delta_sync import bitmap

try:  # Triton is optional at import time (CPU-only test environments).
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


def triton_available() -> bool:
    return bool(_TRITON_AVAILABLE)


def _can_use_triton(*tensors: torch.Tensor) -> bool:
    return _TRITON_AVAILABLE and all(bool(t.is_cuda) for t in tensors)


def aligned_bitmap_bytes(numel: int) -> int:
    """Byte capacity padded to a 4-byte boundary for uint32 bitmap kernels."""
    nbytes = bitmap.packed_bytes(numel)
    return (nbytes + 3) // 4 * 4


def _aligned_storage(tensor: torch.Tensor) -> torch.Tensor | None:
    if tensor.dim() != 1 or tensor.dtype is not torch.uint8:
        return None
    storage = tensor.untyped_storage()
    if storage.data_ptr() % 4 != 0:
        return None
    byte_len = tensor.numel()
    if byte_len % 4 != 0 or tensor.storage_offset() != 0:
        return None
    if not tensor.is_contiguous():
        return None
    return tensor.view(torch.uint32)


# ---------------------------------------------------------------------------
# T2-2: old/new shard comparison ORed into a packed rank bitmap
# ---------------------------------------------------------------------------

if _TRITON_AVAILABLE:

    @triton.jit
    def _compare_or_kernel(
        old_ptr,
        new_ptr,
        bitmap_ptr,
        numel,
        bit_offset,
        BLOCK_WORDS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        numel = tl.cast(numel, tl.int64)
        bit_offset = tl.cast(bit_offset, tl.int64)
        first_word = bit_offset // 32
        last_word = (bit_offset + numel - 1) // 32
        words = first_word + pid * BLOCK_WORDS + tl.arange(0, BLOCK_WORDS)
        lane = tl.arange(0, 32)
        bit_pos = words[:, None].to(tl.int64) * 32 + lane[None, :].to(tl.int64)
        elem = bit_pos - bit_offset
        valid = (elem >= 0) & (elem < numel)
        safe = tl.where(valid, elem, 0)
        old = tl.load(old_ptr + safe, mask=valid, other=0)
        new = tl.load(new_ptr + safe, mask=valid, other=0)
        changed = valid & (old != new)
        one = tl.full((1, 32), 1, tl.uint32)
        shifts = lane[None, :].to(tl.uint32)
        word_bits = tl.sum(
            tl.where(changed, one << shifts, tl.zeros((1, 32), tl.uint32)),
            axis=1,
        )
        in_range = (words >= first_word) & (words <= last_word)
        edge = (words == first_word) | (words == last_word)
        middle = in_range & (~edge)
        current = tl.load(bitmap_ptr + words, mask=middle, other=0)
        tl.store(bitmap_ptr + words, current | word_bits, mask=middle)
        tl.atomic_or(bitmap_ptr + words, word_bits, mask=in_range & edge)


def compare_or_bitmap_reference(
    old_view: torch.Tensor,
    new_view: torch.Tensor,
    bitmap_tensor: torch.Tensor,
    bit_offset: int,
    *,
    tile_bits: int = 1 << 20,
) -> None:
    """Pure-PyTorch reference: OR changed-element bits into ``bitmap_tensor``."""
    if old_view.dtype not in (torch.int16, torch.int32):
        raise ValueError(f"unsupported comparison view dtype {old_view.dtype}")
    if new_view.dtype != old_view.dtype:
        raise ValueError("old and new comparison views must share dtype")
    numel = old_view.numel()
    if new_view.numel() != numel:
        raise ValueError("old and new comparison views must share numel")
    if bit_offset < 0 or bit_offset + numel > bitmap_tensor.numel() * 8:
        raise ValueError(
            f"bit range [{bit_offset}, {bit_offset + numel}) exceeds bitmap "
            f"capacity {bitmap_tensor.numel() * 8}"
        )
    if tile_bits <= 0:
        raise ValueError("tile_bits must be positive")
    done = 0
    while done < numel:
        chunk = min(tile_bits, numel - done)
        changed = old_view[done : done + chunk] != new_view[done : done + chunk]
        bitmap.or_bool_mask(bitmap_tensor, bit_offset + done, changed, tile_bits=tile_bits)
        done += chunk


def compare_or_bitmap(
    old_view: torch.Tensor,
    new_view: torch.Tensor,
    bitmap_tensor: torch.Tensor,
    bit_offset: int,
    *,
    bitmap_storage: torch.Tensor | None = None,
    tile_bits: int = 1 << 20,
) -> None:
    """OR changed-element bits into ``bitmap_tensor`` using Triton on CUDA."""
    storage = bitmap_storage if bitmap_storage is not None else bitmap_tensor
    if (
        _can_use_triton(old_view, new_view, storage)
        and old_view.is_contiguous()
        and new_view.is_contiguous()
        and old_view.numel() > 0
    ):
        words = _aligned_storage(storage)
        if words is not None:
            first_word = bit_offset // 32
            last_word = (bit_offset + old_view.numel() - 1) // 32
            block_words = 128
            grid = (last_word - first_word + 1 + block_words - 1) // block_words
            _compare_or_kernel[(grid,)](
                old_view,
                new_view,
                words,
                int(old_view.numel()),
                int(bit_offset),
                BLOCK_WORDS=block_words,
            )
            return
    compare_or_bitmap_reference(
        old_view, new_view, bitmap_tensor, bit_offset, tile_bits=tile_bits
    )


# ---------------------------------------------------------------------------
# T2-3: scatter packed box bits directly into a packed HF bitmap
# ---------------------------------------------------------------------------

if _TRITON_AVAILABLE:

    @triton.jit
    def _scatter_box_bits_kernel(
        values_ptr,
        bitmap_ptr,
        hf_offset,
        total_bits,
        d0,
        d1,
        d2,
        d3,
        s0,
        s1,
        s2,
        s3,
        NDIM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        hf_offset = tl.cast(hf_offset, tl.int64)
        total_bits = tl.cast(total_bits, tl.int64)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        in_range = offs < total_bits
        safe_offs = tl.where(in_range, offs, 0)
        raw = tl.load(values_ptr + (safe_offs >> 3), mask=in_range, other=0)
        bit = (raw.to(tl.int32) >> ((safe_offs & 7).to(tl.int32))) & 1
        changed = in_range & (bit != 0)

        dst = tl.zeros((BLOCK,), tl.int64) + hf_offset
        if NDIM == 1:
            dst = dst + safe_offs * s0
        elif NDIM == 2:
            c1 = safe_offs % d1
            c0 = safe_offs // d1
            dst = dst + c0 * s0 + c1 * s1
        elif NDIM == 3:
            c2 = safe_offs % d2
            rem = safe_offs // d2
            c1 = rem % d1
            c0 = rem // d1
            dst = dst + c0 * s0 + c1 * s1 + c2 * s2
        else:
            c3 = safe_offs % d3
            rem = safe_offs // d3
            c2 = rem % d2
            rem = rem // d2
            c1 = rem % d1
            c0 = rem // d1
            dst = dst + c0 * s0 + c1 * s1 + c2 * s2 + c3 * s3

        word = dst >> 5
        bit_in_word = (dst & 31).to(tl.uint32)
        mask = changed & (dst >= 0)
        tl.atomic_or(
            bitmap_ptr + word,
            tl.full((BLOCK,), 1, tl.uint32) << bit_in_word,
            mask=mask,
        )


def _box_hf_bit_positions(
    hf_bit_offset: int,
    dims: tuple[int, ...],
    hf_strides: tuple[int, ...],
    bit_length: int,
    device: torch.device,
) -> torch.Tensor:
    offs = torch.arange(bit_length, dtype=torch.int64, device=device)
    rem = offs
    dst = torch.full_like(offs, int(hf_bit_offset))
    for dim, stride in zip(reversed(dims), reversed(hf_strides)):
        coord = rem % int(dim)
        rem = rem // int(dim)
        dst = dst + coord * int(stride)
    return dst


def scatter_box_bits_reference(
    bitmap_tensor: torch.Tensor,
    hf_bit_offset: int,
    dims: tuple[int, ...],
    hf_strides: tuple[int, ...],
    packed_values: torch.Tensor,
    bit_length: int,
) -> None:
    """Pure-PyTorch reference: write packed box bits into ``bitmap_tensor``."""
    if bit_length <= 0:
        return
    if packed_values.numel() < bitmap.packed_bytes(bit_length):
        raise ValueError(
            f"packed box has {packed_values.numel()} bytes, need "
            f"{bitmap.packed_bytes(bit_length)} for {bit_length} bits"
        )
    device = bitmap_tensor.device
    offs = torch.arange(bit_length, dtype=torch.int64, device=device)
    raw = packed_values[: bitmap.packed_bytes(bit_length)].to(device=device)
    bits = ((raw[offs >> 3] >> (offs & 7).to(torch.uint8)) & 1).to(torch.bool)
    if not bool(bits.any()):
        return
    dst = _box_hf_bit_positions(
        hf_bit_offset, dims, hf_strides, bit_length, device
    )[bits]
    limit = bitmap_tensor.numel() * 8
    if bool((dst < 0).any()) or bool((dst >= limit).any()):
        raise ValueError(
            f"box bit range exceeds bitmap capacity {limit} bits"
        )
    byte_idx = dst >> 3
    masks = (torch.ones_like(dst) << (dst & 7)).to(torch.int64)
    uniq, inverse = torch.unique(byte_idx, return_inverse=True)
    sums = torch.zeros(uniq.numel(), dtype=torch.int64, device=device)
    sums.index_add_(0, inverse, masks)
    merged = bitmap_tensor[uniq].to(torch.int64) | sums
    bitmap_tensor[uniq] = (merged & 0xFF).to(torch.uint8)


def scatter_box_bits(
    bitmap_tensor: torch.Tensor,
    hf_bit_offset: int,
    dims: tuple[int, ...],
    hf_strides: tuple[int, ...],
    packed_values: torch.Tensor,
    bit_length: int | None = None,
    *,
    bitmap_storage: torch.Tensor | None = None,
) -> None:
    """Write packed box bits into a packed HF bitmap (Triton on CUDA)."""
    if bit_length is None:
        bit_length = 1
        for dim in dims:
            bit_length *= int(dim)
    if bit_length <= 0:
        return
    if len(dims) != len(hf_strides):
        raise ValueError("dims and hf_strides must have the same length")
    if packed_values.dtype is not torch.uint8:
        raise ValueError("packed_values must be uint8 packed bits")
    if packed_values.numel() < bitmap.packed_bytes(bit_length):
        raise ValueError(
            f"packed box has {packed_values.numel()} bytes, need "
            f"{bitmap.packed_bytes(bit_length)} for {bit_length} bits"
        )
    if (
        _TRITON_AVAILABLE
        and 1 <= len(dims) <= 4
        and _can_use_triton(bitmap_tensor, packed_values)
        and bitmap_tensor.is_contiguous()
        and packed_values.is_contiguous()
    ):
        storage = bitmap_storage if bitmap_storage is not None else bitmap_tensor
        words = _aligned_storage(storage)
        if words is not None:
            padded_dims = tuple(int(d) for d in dims) + (1,) * (4 - len(dims))
            padded_strides = tuple(int(s) for s in hf_strides) + (0,) * (
                4 - len(dims)
            )
            block = 2048
            grid = (bit_length + block - 1) // block
            _scatter_box_bits_kernel[(grid,)](
                packed_values,
                words,
                int(hf_bit_offset),
                int(bit_length),
                padded_dims[0],
                padded_dims[1],
                padded_dims[2],
                padded_dims[3],
                padded_strides[0],
                padded_strides[1],
                padded_strides[2],
                padded_strides[3],
                NDIM=len(dims),
                BLOCK=block,
            )
            return
    scatter_box_bits_reference(
        bitmap_tensor, hf_bit_offset, dims, hf_strides, packed_values, bit_length
    )


# ---------------------------------------------------------------------------
# PERF-1: whole-range packed bit copy between two bitmaps
# ---------------------------------------------------------------------------

if _TRITON_AVAILABLE:

    @triton.jit
    def _copy_bits_kernel(
        src_ptr,
        dst_ptr,
        src_bit_offset,
        dst_bit_offset,
        bit_length,
        src_numel,
        dst_byte_start,
        dst_nbytes,
        dst_shift,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        src_bit_offset = tl.cast(src_bit_offset, tl.int64)
        dst_bit_offset = tl.cast(dst_bit_offset, tl.int64)
        bit_length = tl.cast(bit_length, tl.int64)
        src_numel = tl.cast(src_numel, tl.int64)
        dst_byte_start = tl.cast(dst_byte_start, tl.int64)
        dst_nbytes = tl.cast(dst_nbytes, tl.int64)
        idx = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        active = idx < dst_nbytes
        j = dst_byte_start + idx
        base = (idx << 3) + src_bit_offset - dst_shift
        sb = base >> 3
        sh = (base & 7).to(tl.int32)
        lo_ok = active & (sb >= 0) & (sb < src_numel)
        hi_ok = active & (sb + 1 >= 0) & (sb + 1 < src_numel)
        lo = tl.load(src_ptr + sb, mask=lo_ok, other=0).to(tl.int32)
        hi = tl.load(src_ptr + sb + 1, mask=hi_ok, other=0).to(tl.int32)
        val = ((lo >> sh) | ((hi << (8 - sh)) & 0xFF)) & 0xFF

        lo_k = (dst_shift - (idx << 3)).to(tl.int32)
        lo_k = tl.minimum(tl.maximum(lo_k, 0), 8)
        hi_k = (bit_length + dst_shift - (idx << 3)).to(tl.int32)
        hi_k = tl.minimum(tl.maximum(hi_k, 0), 8)
        ones = tl.full((BLOCK,), 1, tl.int32)
        mask = ((ones << hi_k) - 1) & ~((ones << lo_k) - 1) & 0xFF
        val = val & mask

        cur = tl.load(dst_ptr + j, mask=active, other=0).to(tl.int32)
        tl.store(dst_ptr + j, (cur | val).to(tl.uint8), mask=active)


def copy_bits_into_applicable(src: torch.Tensor, dst: torch.Tensor) -> bool:
    """Whether :func:`copy_bits_into_triton` will run for these tensors."""
    return (
        _TRITON_AVAILABLE
        and _can_use_triton(src, dst)
        and src.dtype is torch.uint8
        and dst.dtype is torch.uint8
        and src.is_contiguous()
        and dst.is_contiguous()
    )


def copy_bits_into_triton(
    src: torch.Tensor,
    src_bit_offset: int,
    dst: torch.Tensor,
    dst_bit_offset: int,
    bit_length: int,
    *,
    block: int = 4096,
) -> bool:
    """OR a whole bit range from ``src`` into ``dst`` with one Triton launch.

    Returns ``False`` when the Triton path does not apply (caller falls back
    to the pure-PyTorch reference).  Each program handles ``block`` destination
    bytes; boundary bytes shared with adjacent calls are ORed into ``dst``.
    """
    if bit_length <= 0:
        return True
    if not copy_bits_into_applicable(src, dst):
        return False
    dst_byte_start = dst_bit_offset // 8
    dst_byte_end = (dst_bit_offset + bit_length - 1) // 8
    dst_nbytes = dst_byte_end - dst_byte_start + 1
    grid = ((dst_nbytes + block - 1) // block,)
    _copy_bits_kernel[grid](
        src,
        dst,
        int(src_bit_offset),
        int(dst_bit_offset),
        int(bit_length),
        int(src.numel()),
        int(dst_byte_start),
        int(dst_nbytes),
        int(dst_bit_offset % 8),
        BLOCK=block,
    )
    return True


# ---------------------------------------------------------------------------
# T2-4: compact changed values directly into a destination byte slice
# ---------------------------------------------------------------------------

if _TRITON_AVAILABLE:

    @triton.jit
    def _bitmap_block_counts_kernel(
        bitmap_ptr,
        bit_length,
        counts_ptr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        bit_length = tl.cast(bit_length, tl.int64)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        valid = offs < bit_length
        safe = tl.where(valid, offs, 0)
        raw = tl.load(bitmap_ptr + (safe >> 3), mask=valid, other=0)
        changed = valid & (((raw.to(tl.int32) >> ((safe & 7).to(tl.int32))) & 1) != 0)
        tl.store(counts_ptr + pid, tl.sum(changed.to(tl.int32), axis=0))

    @triton.jit
    def _select_changed_kernel(
        tensor_ptr,
        bitmap_ptr,
        offsets_ptr,
        dest_ptr,
        bit_length,
        value_count,
        ELEM_BYTES: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        bit_length = tl.cast(bit_length, tl.int64)
        value_count = tl.cast(value_count, tl.int64)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        valid = offs < bit_length
        safe = tl.where(valid, offs, 0)
        raw = tl.load(bitmap_ptr + (safe >> 3), mask=valid, other=0)
        changed = valid & (((raw.to(tl.int32) >> ((safe & 7).to(tl.int32))) & 1) != 0)
        vals = tl.load(tensor_ptr + safe, mask=changed, other=0)
        prefix = tl.cumsum(changed.to(tl.int32), axis=0) - 1
        base = tl.load(offsets_ptr + pid)
        dest_index = base.to(tl.int64) + prefix.to(tl.int64)
        keep = changed & (dest_index < value_count)
        dest_index = tl.where(keep, dest_index, 0)
        val32 = vals.to(tl.int32)
        for byte_index in tl.static_range(ELEM_BYTES):
            byte_val = ((val32 >> (8 * byte_index)) & 0xFF).to(tl.uint8)
            tl.store(
                dest_ptr + dest_index * ELEM_BYTES + byte_index,
                byte_val,
                mask=keep,
            )


_SELECT_BLOCK = 4096


def select_changed_into_reference(
    tensor: torch.Tensor,
    packed_bitmap: torch.Tensor,
    bit_length: int,
    value_count: int,
    dest_bytes: torch.Tensor,
    *,
    tile_bits: int = 1 << 20,
) -> None:
    """Pure-PyTorch reference: write changed raw values into ``dest_bytes``."""
    if tile_bits <= 0:
        raise ValueError("tile_bits must be positive")
    if value_count < 0:
        raise ValueError("value_count must be non-negative")
    elem_bytes = tensor.element_size()
    if dest_bytes.dtype is not torch.uint8 or dest_bytes.numel() < value_count * elem_bytes:
        raise ValueError("dest_bytes slice is too small for value_count elements")
    if bit_length == 0 or value_count == 0:
        return
    raw_dtype = torch.int16 if elem_bytes == 2 else torch.int32
    if elem_bytes not in (2, 4):
        raise ValueError(f"unsupported element size {elem_bytes}")
    flat = tensor.reshape(-1)
    flat_raw = flat.view(raw_dtype)
    ranges = []
    position = 0
    while position < bit_length:
        chunk = min(tile_bits, bit_length - position)
        ranges.append((position, chunk))
        position += chunk
    counts = torch.stack(
        [
            bitmap.popcount_device(bitmap.extract_bits(packed_bitmap, pos, chunk), chunk)
            for pos, chunk in ranges
        ]
    )
    offsets = torch.cumsum(counts, dim=0) - counts
    byte_offsets = torch.arange(elem_bytes, dtype=torch.int64, device=dest_bytes.device)
    for (pos, chunk), offset in zip(ranges, offsets):
        tile = bitmap.extract_bits(packed_bitmap, pos, chunk)
        changed = bitmap.unpack_bools(tile, chunk)
        if not bool(changed.any()):
            continue
        local = torch.nonzero(changed, as_tuple=False).squeeze(1)
        rank = (torch.cumsum(changed.to(torch.int64), dim=0) - 1)[local]
        dest_rank = offset + rank
        keep = dest_rank < value_count
        if not bool(keep.any()):
            continue
        local = local[keep]
        dest_rank = dest_rank[keep]
        selected = flat_raw[pos : pos + chunk][local].contiguous()
        selected_bytes = selected.view(torch.uint8)
        dest_idx = (
            dest_rank[:, None] * elem_bytes + byte_offsets[None, :]
        ).reshape(-1)
        dest_bytes.index_copy_(0, dest_idx, selected_bytes)


def select_changed_into(
    tensor: torch.Tensor,
    packed_bitmap: torch.Tensor,
    bit_length: int,
    value_count: int,
    dest_bytes: torch.Tensor,
    *,
    tile_bits: int = 1 << 20,
) -> None:
    """Write changed values directly into a bucket byte view (Triton on CUDA)."""
    elem_bytes = tensor.element_size()
    if dest_bytes.dtype is not torch.uint8 or dest_bytes.numel() < value_count * elem_bytes:
        raise ValueError("dest_bytes slice is too small for value_count elements")
    if bit_length == 0 or value_count == 0:
        return
    if elem_bytes not in (2, 4):
        raise ValueError(f"unsupported element size {elem_bytes}")
    if (
        _TRITON_AVAILABLE
        and _can_use_triton(tensor, packed_bitmap, dest_bytes)
        and packed_bitmap.is_contiguous()
        and dest_bytes.is_contiguous()
    ):
        raw_dtype = torch.int16 if elem_bytes == 2 else torch.int32
        flat_raw = tensor.reshape(-1).view(raw_dtype)
        if flat_raw.is_contiguous():
            block = _SELECT_BLOCK
            num_blocks = (bit_length + block - 1) // block
            device = tensor.device
            counts = torch.empty(num_blocks, dtype=torch.int32, device=device)
            _bitmap_block_counts_kernel[(num_blocks,)](
                packed_bitmap, int(bit_length), counts, BLOCK=block
            )
            offsets = torch.cumsum(counts.to(torch.int64), dim=0) - counts.to(
                torch.int64
            )
            offsets = offsets.to(torch.int64)
            _select_changed_kernel[(num_blocks,)](
                flat_raw,
                packed_bitmap,
                offsets,
                dest_bytes,
                int(bit_length),
                int(value_count),
                ELEM_BYTES=elem_bytes,
                BLOCK=block,
            )
            return
    select_changed_into_reference(
        tensor,
        packed_bitmap,
        bit_length,
        value_count,
        dest_bytes,
        tile_bits=tile_bits,
    )


# ---------------------------------------------------------------------------
# IDX: compact bitmap positions into an int32/int64 index list
# ---------------------------------------------------------------------------

if _TRITON_AVAILABLE:

    @triton.jit
    def _bitmap_to_indices_kernel(
        bitmap_ptr,
        offsets_ptr,
        dest_ptr,
        bit_length,
        value_count,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        bit_length = tl.cast(bit_length, tl.int64)
        value_count = tl.cast(value_count, tl.int64)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        valid = offs < bit_length
        safe = tl.where(valid, offs, 0)
        raw = tl.load(bitmap_ptr + (safe >> 3), mask=valid, other=0)
        changed = valid & (((raw.to(tl.int32) >> ((safe & 7).to(tl.int32))) & 1) != 0)
        prefix = tl.cumsum(changed.to(tl.int32), axis=0) - 1
        base = tl.load(offsets_ptr + pid)
        dest_index = base.to(tl.int64) + prefix.to(tl.int64)
        keep = changed & (dest_index < value_count)
        dest_index = tl.where(keep, dest_index, 0)
        idx_val = safe.to(tl.int64)
        for byte_index in tl.static_range(WIDTH):
            byte_val = ((idx_val >> (8 * byte_index)) & 0xFF).to(tl.uint8)
            tl.store(
                dest_ptr + dest_index * WIDTH + byte_index,
                byte_val,
                mask=keep,
            )


def bitmap_to_indices_reference(
    packed_bitmap: torch.Tensor,
    bit_length: int,
    value_count: int,
    out_bytes: torch.Tensor,
    width: int,
    *,
    tile_bits: int = 1 << 20,
) -> None:
    """Pure-PyTorch reference: write changed element indices into ``out_bytes``."""
    if width not in (4, 8):
        raise ValueError(f"unsupported index width {width}")
    if tile_bits <= 0:
        raise ValueError("tile_bits must be positive")
    if value_count < 0:
        raise ValueError("value_count must be non-negative")
    if out_bytes.dtype is not torch.uint8 or out_bytes.numel() < value_count * width:
        raise ValueError("out_bytes slice is too small for value_count indices")
    if bit_length == 0 or value_count == 0:
        return
    if width == 4 and bit_length > 2**31 - 1:
        raise ValueError("int32 index list cannot cover bit_length > 2^31-1")
    dtype = torch.int32 if width == 4 else torch.int64
    byte_offsets = torch.arange(width, dtype=torch.int64, device=out_bytes.device)
    ranges = []
    position = 0
    while position < bit_length:
        chunk = min(tile_bits, bit_length - position)
        ranges.append((position, chunk))
        position += chunk
    counts = torch.stack(
        [
            bitmap.popcount_device(bitmap.extract_bits(packed_bitmap, pos, chunk), chunk)
            for pos, chunk in ranges
        ]
    )
    offsets = torch.cumsum(counts, dim=0) - counts
    for (position, chunk), offset in zip(ranges, offsets):
        tile = bitmap.extract_bits(packed_bitmap, position, chunk)
        changed = bitmap.unpack_bools(tile, chunk)
        if bool(changed.any()):
            local = torch.nonzero(changed, as_tuple=False).squeeze(1)
            rank = (torch.cumsum(changed.to(torch.int64), dim=0) - 1)[local]
            rank = offset + rank
            keep = rank < value_count
            local = local[keep]
            rank = rank[keep]
            values = (local + position).to(dtype).contiguous().view(torch.uint8)
            dest_idx = (
                rank[:, None] * width + byte_offsets[None, :]
            ).reshape(-1)
            out_bytes.index_copy_(0, dest_idx, values.reshape(-1))


def bitmap_to_indices_into(
    packed_bitmap: torch.Tensor,
    bit_length: int,
    value_count: int,
    out_bytes: torch.Tensor,
    width: int,
    *,
    tile_bits: int = 1 << 20,
) -> None:
    """Write changed element indices into a byte view (Triton on CUDA)."""
    if width not in (4, 8):
        raise ValueError(f"unsupported index width {width}")
    if out_bytes.dtype is not torch.uint8 or out_bytes.numel() < value_count * width:
        raise ValueError("out_bytes slice is too small for value_count indices")
    if bit_length == 0 or value_count == 0:
        return
    if (
        _TRITON_AVAILABLE
        and _can_use_triton(packed_bitmap, out_bytes)
        and packed_bitmap.is_contiguous()
        and out_bytes.is_contiguous()
    ):
        block = _SELECT_BLOCK
        num_blocks = (bit_length + block - 1) // block
        counts = torch.empty(num_blocks, dtype=torch.int32, device=packed_bitmap.device)
        _bitmap_block_counts_kernel[(num_blocks,)](
            packed_bitmap, int(bit_length), counts, BLOCK=block
        )
        offsets = torch.cumsum(counts.to(torch.int64), dim=0) - counts.to(torch.int64)
        _bitmap_to_indices_kernel[(num_blocks,)](
            packed_bitmap,
            offsets,
            out_bytes,
            int(bit_length),
            int(value_count),
            WIDTH=width,
            BLOCK=block,
        )
        return
    bitmap_to_indices_reference(
        packed_bitmap, bit_length, value_count, out_bytes, width, tile_bits=tile_bits
    )
