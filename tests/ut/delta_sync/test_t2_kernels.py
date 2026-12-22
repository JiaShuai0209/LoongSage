"""CPU reference tests for the T2 bitmap kernels and sender paths."""

from __future__ import annotations

import pytest
import torch

from coda.delta_sync import bitmap, kernels
from coda.delta_sync.types import TensorEncoding
from coda.delta_sync.contribution import ContributionTableBuilder, direct_regions
from coda.delta_sync.pack import StreamingBitmapSink
from coda.delta_sync.tracker_attach import default_snapshot_budget_bytes


def _padded(numel: int, device="cpu"):
    nbytes = bitmap.packed_bytes(numel)
    aligned = kernels.aligned_bitmap_bytes(numel)
    storage = torch.zeros(aligned, dtype=torch.uint8, device=device)
    return storage, storage[:nbytes]


@pytest.mark.parametrize("dtype", [torch.int16, torch.int32])
def test_compare_or_bitmap_offsets_lengths_and_cumulative_or(dtype):
    old = torch.tensor(
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] * 20,
        dtype=dtype,
    )
    new = old.clone()
    new[1] = 99
    new[31] = 98
    new[33] = 97
    numel = old.numel()
    for offset, length in (
        (0, numel),
        (3, 17),
        (31, 33),
        (33, 65),
        (5, 129),
    ):
        storage, bm = _padded(offset + length + 8)
        expected = torch.zeros(offset + length + 8, dtype=torch.bool)
        kernels.compare_or_bitmap(
            old[:length], new[:length], bm, offset, bitmap_storage=storage
        )
        changed = (old[:length] != new[:length])
        expected[offset : offset + length] = changed
        assert torch.equal(bitmap.unpack_bools(bm, offset + length + 8), expected)
        # Second call with a different range ORs instead of overwriting.
        other = old[:length].clone()
        other[2] = 77
        kernels.compare_or_bitmap(
            old[:length], other, bm, offset, bitmap_storage=storage
        )
        expected[offset + 2] = True
        assert torch.equal(bitmap.unpack_bools(bm, offset + length + 8), expected)


def test_compare_or_bitmap_crosses_program_boundary():
    numel = 128 * 32 * 3 + 17
    old = torch.arange(numel, dtype=torch.int32)
    new = old.clone()
    new[[0, 32, 128 * 32 - 1, 128 * 32, numel - 1]] = -1
    storage, bm = _padded(numel)
    kernels.compare_or_bitmap(old, new, bm, 0, bitmap_storage=storage)
    got = bitmap.unpack_bools(bm, numel)
    expected = old != new
    assert torch.equal(got, expected)


def test_scatter_box_bits_row_column_and_unaligned_start():
    rows, cols = 6, 7
    numel = rows * cols
    storage, bm = _padded(numel + 5)
    expected = torch.zeros(numel + 5, dtype=torch.bool)

    # Row split: first 3 columns then last 4 columns (strided column boxes).
    left = torch.rand(rows, 3) > 0.5
    right = torch.rand(rows, 4) > 0.5
    kernels.scatter_box_bits(
        bm, 0, (rows, 3), (cols, 1), bitmap.pack_bools(left.reshape(-1)), rows * 3,
        bitmap_storage=storage,
    )
    kernels.scatter_box_bits(
        bm, 3, (rows, 4), (cols, 1), bitmap.pack_bools(right.reshape(-1)), rows * 4,
        bitmap_storage=storage,
    )
    expected[:numel] = torch.cat([left, right], dim=1).reshape(-1)
    assert torch.equal(bitmap.unpack_bools(bm, numel), expected[:numel])

    # Non-8-aligned start.
    storage2, bm2 = _padded(60)
    values = torch.rand(4, 5) > 0.5
    kernels.scatter_box_bits(
        bm2, 3, (4, 5), (8, 1), bitmap.pack_bools(values.reshape(-1)), 20,
        bitmap_storage=storage2,
    )
    dense = torch.zeros(60, dtype=torch.bool)
    for r in range(4):
        for c in range(5):
            dense[3 + r * 8 + c] = values[r, c]
    assert torch.equal(bitmap.unpack_bools(bm2, 60), dense)


def test_streaming_bitmap_sink_packed_matches_dense_boxes():
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("w", (5, 7), torch.bfloat16)
    builder.add_regions(tid, direct_regions(0, 0, (5, 7)))
    table = builder.build()
    sink = StreamingBitmapSink(table, device=torch.device("cpu"))
    grid = torch.rand(5, 7) > 0.5
    left = grid[:, :3].reshape(-1)
    right = grid[:, 3:].reshape(-1)
    sink.begin_tensor(tid)
    sink.write_packed_box(tid, 0, (5, 3), (7, 1), bitmap.pack_bools(left), 15)
    sink.write_packed_box(tid, 3, (5, 4), (7, 1), bitmap.pack_bools(right), 20)
    out = sink.take_packed(tid)
    expected = grid.reshape(-1)
    assert torch.equal(bitmap.unpack_bools(out, 35), expected)
    assert sink.peak_resident_bitmap_bytes <= bitmap.packed_bytes(35)


def test_select_changed_into_reference_raw_bytes_bf16_fp32_and_edges():
    gen = torch.Generator().manual_seed(7)
    for dtype, numel in ((torch.bfloat16, 37), (torch.float32, 29)):
        tensor = torch.randn(numel, generator=gen).to(dtype)
        for ratio in (0.0, 0.3, 1.0):
            mask = torch.rand(numel, generator=gen) < ratio
            if ratio == 1.0:
                mask = torch.ones(numel, dtype=torch.bool)
            packed = bitmap.pack_bools(mask)
            k = int(mask.sum().item())
            dest = torch.zeros(k * tensor.element_size(), dtype=torch.uint8)
            kernels.select_changed_into_reference(
                tensor, packed, numel, k, dest
            )
            expected = tensor.reshape(-1)[mask].contiguous().view(torch.uint8)
            assert torch.equal(dest, expected)


def test_default_snapshot_budget_prefers_live_chunks_and_allows_override():
    class _Chunk:
        def __init__(self, params):
            self.params = tuple(params)

    class _Offloader:
        def __init__(self, chunks):
            self.chunks = tuple(chunks)

    p1 = torch.zeros(8, dtype=torch.bfloat16)
    p2 = torch.zeros(16, dtype=torch.bfloat16)
    offloader = _Offloader([_Chunk([p1]), _Chunk([p2])])
    dist_opt = type("D", (), {"optimizer": None, "_optimizer_state_offloader": offloader})()
    optimizer = type("O", (), {"chained_optimizers": [dist_opt]})()
    cfg = {"transfer_mesh": {"delta_sync": {"snapshot_budget_mb": 0}}}
    assert default_snapshot_budget_bytes(cfg, optimizer) == p2.numel() * 2
    cfg_override = {"transfer_mesh": {"delta_sync": {"snapshot_budget_mb": 2}}}
    assert default_snapshot_budget_bytes(cfg_override, optimizer) == 2 * 1024 * 1024
    # No live chunks: convert configured chunk target (F32 Adam schema /6).
    cfg_fallback = {
        "transfer_mesh": {"delta_sync": {}},
        "megatron": {"optimizer": {"optimizer_state_offload_chunk_size_mb": 12}},
    }
    plain_opt = type("O", (), {"chained_optimizers": [type("D", (), {"optimizer": None})()]})()
    assert default_snapshot_budget_bytes(cfg_fallback, plain_opt) == 2 * 1024 * 1024


def test_packer_uses_device_checks_not_per_tensor_host_read(monkeypatch):
    from coda.delta_sync.pack import StreamingBitmapSource, StreamingWeightPacker
    from coda.delta_sync.plan import build_plan

    def fail(*args, **kwargs):
        raise AssertionError("per-tensor host read must not be called")

    monkeypatch.setattr(bitmap, "popcount_and_tail_ok", fail)
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("w", (17,), torch.float32)
    builder.add_regions(tid, direct_regions(0, 0, (17,)))
    table = builder.build()
    plan = build_plan(table, global_counts=[2], dense_fallback_byte_ratio=10.0)
    mask = torch.zeros(17, dtype=torch.bool)
    mask[[1, 5]] = True
    packed_local = bitmap.pack_bools(mask)
    source = StreamingBitmapSource(
        table, plan, packed_local, rank=0, world_size=1, reorder_rank=0,
        window_bytes=64,
    )

    class _Sender:
        def __init__(self):
            self.delta_calls = 0
            self.end_called = 0

        def send_delta(self, **kwargs):
            self.delta_calls += 1

        def send_end(self):
            self.end_called += 1

        def send_abort(self, reason=""):
            pass

    sender = _Sender()
    packer = StreamingWeightPacker(table, plan, source, sender, broadcast_source=True)
    stats = packer.run([("w", torch.arange(17, dtype=torch.float32))])
    assert sender.delta_calls == 1 and sender.end_called == 1
    assert stats.delta_value_bytes == 8


@pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels.triton_available(),
    reason="Triton CUDA path requires CUDA and triton",
)
def test_gpu_triton_paths_match_reference():
    device = torch.device("cuda")
    # compare_or_bitmap
    old = torch.arange(4099, dtype=torch.int16, device=device)
    new = old.clone()
    new[[0, 3, 31, 33, 4096]] = -1
    storage, bm = _padded(4107, device=device)
    ref_storage, ref_bm = _padded(4107, device="cpu")
    kernels.compare_or_bitmap(old, new, bm, 5, bitmap_storage=storage)
    kernels.compare_or_bitmap_reference(
        old.cpu(), new.cpu(), ref_bm, 5
    )
    assert torch.equal(bitmap.unpack_bools(bm.cpu(), 4107), bitmap.unpack_bools(ref_bm, 4107))

    # scatter_box_bits
    storage, bm = _padded(100, device=device)
    values = (torch.rand(4, 5, device=device) > 0.5)
    kernels.scatter_box_bits(
        bm, 3, (4, 5), (8, 1), bitmap.pack_bools(values.reshape(-1)), 20,
        bitmap_storage=storage,
    )
    ref_storage, ref_bm = _padded(100, device="cpu")
    kernels.scatter_box_bits_reference(
        ref_bm, 3, (4, 5), (8, 1), bitmap.pack_bools(values.cpu().reshape(-1)), 20
    )
    assert torch.equal(bitmap.unpack_bools(bm.cpu(), 100), bitmap.unpack_bools(ref_bm, 100))

    # select_changed_into
    tensor = torch.randn(257, device=device, dtype=torch.bfloat16)
    mask = torch.rand(257, device=device) > 0.6
    packed = bitmap.pack_bools(mask)
    k = int(mask.sum().item())
    dest = torch.zeros(k * 2, dtype=torch.uint8, device=device)
    kernels.select_changed_into(tensor, packed, 257, k, dest)
    ref_dest = torch.zeros(k * 2, dtype=torch.uint8, device="cpu")
    kernels.select_changed_into_reference(
        tensor.cpu(), packed.cpu(), 257, k, ref_dest
    )
    assert torch.equal(dest.cpu(), ref_dest)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels.triton_available(),
    reason="Triton CUDA path requires CUDA and triton",
)
def test_gpu_copy_bits_into_triton_matches_reference():
    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(31)
    src_cpu = torch.randint(0, 256, (600,), generator=gen, dtype=torch.uint8)
    src = src_cpu.to(device)
    for src_off in range(8):
        for dst_off in range(8):
            for length in (1, 7, 8, 9, 63, 64, 65, 999, 4097):
                total = dst_off + length
                nbytes = bitmap.packed_bytes(total) + 1
                ref = torch.zeros(nbytes, dtype=torch.uint8)
                bitmap.copy_bits_into_reference(src_cpu, src_off, ref, dst_off, length)
                dst = torch.zeros(nbytes, dtype=torch.uint8, device=device)
                assert kernels.copy_bits_into_triton(src, src_off, dst, dst_off, length)
                assert torch.equal(dst.cpu(), ref), (src_off, dst_off, length)

    # Adjacent segments sharing boundary bytes, Triton vs reference.
    segs = [(0, 3, 5), (5, 8, 6), (11, 13, 7), (18, 19, 4099)]
    ref = torch.zeros(600, dtype=torch.uint8)
    dst = torch.zeros(600, dtype=torch.uint8, device=device)
    for src_off, dst_off, length in segs:
        bitmap.copy_bits_into_reference(src_cpu, src_off, ref, dst_off, length)
        assert kernels.copy_bits_into_triton(src, src_off, dst, dst_off, length)
    assert torch.equal(dst.cpu(), ref)

    # Long segment > 1e7 bits (crosses many 4096-byte programs).
    length = 10_000_003
    big_cpu = torch.randint(
        0, 256, (bitmap.packed_bytes(length + 11),), generator=gen, dtype=torch.uint8
    )
    big = big_cpu.to(device)
    dst = torch.zeros(bitmap.packed_bytes(length + 16) + 1, dtype=torch.uint8, device=device)
    assert kernels.copy_bits_into_triton(big, 11, dst, 5, length)
    ref = torch.zeros_like(dst.cpu())
    bitmap.copy_bits_into_reference(big_cpu, 11, ref, 5, length)
    assert torch.equal(dst.cpu(), ref)


_INT32_BOUNDARY = 1 << 31


def _cuda_boundary_bitmap(bit_offset, bit_length, device):
    end = bit_offset + bit_length
    assert bit_offset < _INT32_BOUNDARY <= end
    nbytes = bitmap.packed_bytes(end)
    aligned = kernels.aligned_bitmap_bytes(end)
    storage = torch.zeros(aligned, dtype=torch.uint8, device=device)
    return storage, storage[:nbytes], end


@pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels.triton_available(),
    reason="Triton CUDA path requires CUDA and triton",
)
def test_gpu_compare_or_bitmap_across_int32_boundary():
    device = torch.device("cuda")
    bit_offset = _INT32_BOUNDARY - 1_000_000
    numel = 4_000_000
    storage, bm, end = _cuda_boundary_bitmap(bit_offset, numel, device)
    old = torch.arange(numel, dtype=torch.int16, device=device)
    new = old.clone()
    changed = torch.tensor(
        [0, 999_999, 1_000_000, 1_000_001, 3_999_999], device=device
    )
    new[changed] = -1
    kernels.compare_or_bitmap(
        old, new, bm, bit_offset, bitmap_storage=storage
    )
    assert bitmap.popcount_range(bm, bit_offset, numel) == 5
    assert bitmap.popcount_range(bm, 0, end) == 5
    rel = bit_offset % 8
    local_bytes = bitmap.packed_bytes(rel + numel)
    local = torch.zeros(local_bytes, dtype=torch.uint8)
    mask = torch.zeros(numel, dtype=torch.bool)
    mask[changed.cpu()] = True
    bitmap.or_bool_mask(local, rel, mask)
    got = bm[bit_offset // 8 : bit_offset // 8 + local_bytes].cpu()
    assert torch.equal(got, local)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels.triton_available(),
    reason="Triton CUDA path requires CUDA and triton",
)
def test_gpu_scatter_box_bits_across_int32_boundary():
    device = torch.device("cuda")
    rows, cols = 3, 20
    bit_offset = _INT32_BOUNDARY - 50
    bit_length = rows * cols
    storage, bm, end = _cuda_boundary_bitmap(bit_offset, bit_length, device)
    values = torch.rand(rows, cols, generator=torch.Generator().manual_seed(41)) > 0.5
    packed = bitmap.pack_bools(values.reshape(-1))
    kernels.scatter_box_bits(
        bm, bit_offset, (rows, cols), (cols, 1), packed.to(device), bit_length,
        bitmap_storage=storage,
    )
    ref = torch.zeros(bitmap.packed_bytes(end), dtype=torch.uint8)
    kernels.scatter_box_bits_reference(
        ref, bit_offset, (rows, cols), (cols, 1), packed, bit_length
    )
    start_byte = bit_offset // 8
    stop_byte = bitmap.packed_bytes(end)
    assert torch.equal(bm[start_byte:stop_byte].cpu(), ref[start_byte:stop_byte])


@pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels.triton_available(),
    reason="Triton CUDA path requires CUDA and triton",
)
def test_gpu_copy_bits_into_across_int32_boundary():
    device = torch.device("cuda")
    bit_offset = _INT32_BOUNDARY - 500
    bit_length = 4097
    storage, dst, end = _cuda_boundary_bitmap(bit_offset, bit_length, device)
    gen = torch.Generator().manual_seed(42)
    src_cpu = torch.randint(0, 256, (600,), generator=gen, dtype=torch.uint8)
    src = src_cpu.to(device)
    assert kernels.copy_bits_into_triton(src, 3, dst, bit_offset, bit_length)
    ref = torch.zeros(bitmap.packed_bytes(end), dtype=torch.uint8)
    bitmap.copy_bits_into_reference(src_cpu, 3, ref, bit_offset, bit_length)
    assert torch.equal(dst.cpu(), ref)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels.triton_available(),
    reason="Triton CUDA path requires CUDA and triton",
)
def test_gpu_bitmap_to_indices_across_int32_boundary():
    device = torch.device("cuda")
    bit_length = _INT32_BOUNDARY + 100
    nbytes = bitmap.packed_bytes(bit_length)
    packed = torch.zeros(nbytes, dtype=torch.uint8, device=device)
    positions = torch.tensor(
        [0, 7, _INT32_BOUNDARY - 1, _INT32_BOUNDARY, bit_length - 1],
        dtype=torch.int64, device=device,
    )
    for pos in positions.tolist():
        packed[pos >> 3] |= (1 << (pos & 7))
    k = positions.numel()
    out = torch.zeros(k * 8, dtype=torch.uint8, device=device)
    kernels.bitmap_to_indices_into(packed, bit_length, k, out, 8)
    got = out.cpu().view(torch.int64).tolist()
    assert got == positions.tolist()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels.triton_available(),
    reason="Triton CUDA path requires CUDA and triton",
)
def test_gpu_kernels_accept_unit_scalars():
    """Triton specializes int args equal to 1 as constexpr; kernels must work."""
    device = torch.device("cuda")
    one = 1
    # compare_or_bitmap with numel=1 and bit_offset=1
    for bit_offset in (0, 1, 7, _INT32_BOUNDARY - 1):
        storage, bm, end = _cuda_unit_bitmap(bit_offset, 1, device)
        old = torch.tensor([3], dtype=torch.int16, device=device)
        new = torch.tensor([4], dtype=torch.int16, device=device)
        kernels.compare_or_bitmap(old, new, bm, bit_offset, bitmap_storage=storage)
        assert bitmap.popcount_range(bm, bit_offset, 1) == 1
    # scatter_box_bits with bit_length=1
    for bit_offset in (0, 1, _INT32_BOUNDARY - 1):
        storage, bm, end = _cuda_unit_bitmap(bit_offset, 1, device)
        packed = bitmap.pack_bools(torch.tensor([True])).to(device)
        kernels.scatter_box_bits(
            bm, bit_offset, (1,), (1,), packed, 1, bitmap_storage=storage
        )
        assert bitmap.popcount_range(bm, bit_offset, 1) == 1
    # copy_bits_into with bit_length=1 at offsets 0/1 and across 2^31
    for src_off, dst_off in ((0, 0), (1, 0), (0, 1), (1, 1), (_INT32_BOUNDARY - 1, 0), (0, _INT32_BOUNDARY - 1)):
        src = torch.full((max(2, (src_off + 1 + 7) // 8),), 0xAB, dtype=torch.uint8, device=device)
        storage, dst, end = _cuda_unit_bitmap(dst_off, 1, device)
        assert kernels.copy_bits_into_triton(src, src_off, dst, dst_off, 1)
        ref = torch.zeros(bitmap.packed_bytes(dst_off + 1), dtype=torch.uint8)
        bitmap.copy_bits_into_reference(src.cpu(), src_off, ref, dst_off, 1)
        assert torch.equal(dst.cpu(), ref)
    # select_changed_into with value_count=1, bit_length=1 and across 2^31
    for bit_length, positions in ((1, [0]), (64, [5]), (_INT32_BOUNDARY, [0, _INT32_BOUNDARY - 1])):
        packed_cpu = torch.zeros(bitmap.packed_bytes(bit_length), dtype=torch.uint8)
        for pos in positions:
            packed_cpu[pos >> 3] |= 1 << (pos & 7)
        k = len(positions)
        tensor = torch.zeros(bit_length, dtype=torch.int16, device=device)
        dest = torch.zeros(k * 2, dtype=torch.uint8, device=device)
        kernels.select_changed_into(tensor, packed_cpu.to(device), bit_length, k, dest)
        ref = torch.zeros(k * 2, dtype=torch.uint8)
        kernels.select_changed_into_reference(tensor.cpu(), packed_cpu, bit_length, k, ref)
        assert torch.equal(dest.cpu(), ref)
    # bitmap_to_indices_into with value_count=1 (width 4 and 8) and across 2^31
    for width in (4, 8):
        for bit_length, positions in ((1, [0]), (64, [7]), (_INT32_BOUNDARY, [_INT32_BOUNDARY - 1])):
            packed_cpu = torch.zeros(bitmap.packed_bytes(bit_length), dtype=torch.uint8)
            for pos in positions:
                packed_cpu[pos >> 3] |= 1 << (pos & 7)
            k = len(positions)
            out = torch.zeros(k * width, dtype=torch.uint8, device=device)
            kernels.bitmap_to_indices_into(packed_cpu.to(device), bit_length, k, out, width)
            dt = torch.int32 if width == 4 else torch.int64
            assert out.cpu().view(dt).tolist() == positions


def _cuda_unit_bitmap(bit_offset, bit_length, device):
    end = bit_offset + bit_length
    nbytes = bitmap.packed_bytes(end)
    aligned = kernels.aligned_bitmap_bytes(end)
    storage = torch.zeros(aligned, dtype=torch.uint8, device=device)
    return storage, storage[:nbytes], end


@pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels.triton_available(),
    reason="Triton CUDA path requires CUDA and triton",
)
def test_gpu_compact_changed_indices_triton_matches_reference(monkeypatch):
    from coda.backends.sglang import direct_write

    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(51)

    def payload_view(bitmap_bytes, bit_offset):
        # Mimic payload[bitmap_offset:bitmap_end]: byte-aligned storage offset.
        prefix = torch.randint(0, 256, (bit_offset,), generator=gen, dtype=torch.uint8)
        return torch.cat([prefix, bitmap_bytes]).to(device)

    def never_reference(*a, **kw):
        raise AssertionError("CUDA compact must use the Triton kernel")

    monkeypatch.setattr(kernels, "bitmap_to_indices_reference", never_reference)
    cases = [
        (0, 0),
        (1, 1),
        (37, 3),
        (64, 64),
        (1000, 17),
        (4097, 2000),
        (1 << 16, 300),
    ]
    for bit_length, value_count in cases:
        nbytes = bitmap.packed_bytes(bit_length)
        mask = torch.zeros(nbytes * 8, dtype=torch.bool)
        if value_count:
            pos = torch.randperm(max(bit_length, 1), generator=gen)[:value_count]
            pos = torch.sort(pos).values
            mask[pos] = True
            mask = mask[:bit_length]
        packed = bitmap.pack_bools(mask.to(device))
        for bit_offset in (0, 1, 2, 3, 7):
            payload = payload_view(packed.cpu(), bit_offset)
            view = payload[bit_offset : bit_offset + packed.numel()]
            new_idx = direct_write._compact_changed_indices(view, bit_length, value_count)
            ref_idx = direct_write._compact_changed_indices_reference(packed, bit_length, value_count)
            assert torch.equal(new_idx.cpu(), ref_idx.cpu())
            assert new_idx.numel() == value_count
    # bit_length crossing 2^31 (sparse bits)
    big_len = (1 << 31) + 4096
    nbytes = bitmap.packed_bytes(big_len)
    raw = torch.zeros(nbytes, dtype=torch.uint8)
    positions = [0, 7, 4095, (1 << 31) - 1, 1 << 31, (1 << 31) + 10, big_len - 1]
    for pos in positions:
        raw[pos >> 3] |= 1 << (pos & 7)
    payload_cpu = torch.cat([torch.zeros(5, dtype=torch.uint8), raw])
    payload = payload_cpu.to(device)
    view = payload[5 : 5 + raw.numel()]
    new_idx = direct_write._compact_changed_indices(view, big_len, len(positions))
    assert new_idx.cpu().tolist() == positions


def test_channel_stats_are_per_round_diff_and_reset_after_rebuild():
    from coda.delta_sync.round_runner import (
        _channel_stats_snapshot,
        _fill_channel_stats,
    )
    from coda.delta_sync.reports import WeightSyncReport
    from coda.delta_sync.types import TensorEncoding
    from coda.transfer_mesh.channel import ByteStats

    class _Channel:
        def __init__(self):
            self.stats = ByteStats()

        def get_byte_stats(self):
            return self.stats.copy()

    ch = _Channel()
    report = WeightSyncReport(rank=0, is_broadcast_source=True)
    before = _channel_stats_snapshot(ch)
    ch.stats.logical_payload_bytes[TensorEncoding.FULL] += 100
    ch.stats.metadata_bytes += 5
    ch.stats.control_bytes += 7
    ch.stats.frames += 1
    _fill_channel_stats(report, ch, is_broadcast_source=True, before=before)
    assert report.full_bytes_sent == 100
    assert report.payload_bytes_sent == 100
    assert report.metadata_bytes == 5 and report.frames == 1

    # Next round on the same channel: only the new delta is reported.
    before = _channel_stats_snapshot(ch)
    ch.stats.logical_payload_bytes[TensorEncoding.DELTA] += 40
    ch.stats.frames += 1
    report2 = WeightSyncReport(rank=0, is_broadcast_source=True)
    _fill_channel_stats(report2, ch, is_broadcast_source=True, before=before)
    assert report2.full_bytes_sent == 0
    assert report2.delta_bytes_sent == 40
    assert report2.payload_bytes_sent == 40
    assert report2.metadata_bytes == 0 and report2.frames == 1

    # All-SKIP round still reports metadata/control/frames but zero payload.
    before = _channel_stats_snapshot(ch)
    ch.stats.metadata_bytes += 3
    ch.stats.control_bytes += 2
    ch.stats.frames += 1
    report3 = WeightSyncReport(rank=0, is_broadcast_source=True)
    _fill_channel_stats(report3, ch, is_broadcast_source=True, before=before)
    assert report3.payload_bytes_sent == 0
    assert report3.metadata_bytes == 3 and report3.control_bytes == 2
    assert report3.frames == 1

    # Channel rebuild starts counters from zero, not from the old instance.
    rebuilt = _Channel()
    before = _channel_stats_snapshot(rebuilt)
    rebuilt.stats.logical_payload_bytes[TensorEncoding.FULL] += 9
    report4 = WeightSyncReport(rank=0, is_broadcast_source=True)
    _fill_channel_stats(report4, rebuilt, is_broadcast_source=True, before=before)
    assert report4.payload_bytes_sent == 9


@pytest.mark.parametrize("width", [4, 8])
def test_bitmap_to_indices_reference_matches_dense_positions(width):
    from coda.delta_sync.kernels import bitmap_to_indices_into, bitmap_to_indices_reference

    numel = 100003
    gen = torch.Generator().manual_seed(5)
    for ratio in (0.0, 0.001, 1.0):
        if ratio == 0.0:
            mask = torch.zeros(numel, dtype=torch.bool)
        elif ratio == 1.0:
            mask = torch.ones(numel, dtype=torch.bool)
        else:
            mask = torch.rand(numel, generator=gen) < ratio
        packed = bitmap.pack_bools(mask)
        k = int(mask.sum().item())
        out = torch.zeros(k * width, dtype=torch.uint8)
        bitmap_to_indices_into(packed, numel, k, out, width, tile_bits=4096)
        expected = torch.nonzero(mask, as_tuple=False).squeeze(1).to(
            torch.int32 if width == 4 else torch.int64
        ).contiguous().view(torch.uint8)
        assert torch.equal(out, expected)
        out_ref = torch.zeros(k * width, dtype=torch.uint8)
        bitmap_to_indices_reference(packed, numel, k, out_ref, width, tile_bits=4096)
        assert torch.equal(out_ref, expected)


def test_send_delta_inplace_delta_index_two_tensors_across_two_buckets():
    from coda.transfer_mesh import ManifestEntry, RoundControl, SyncMode, manifest_digest
    from coda.transfer_mesh.channel import TransferMeshChannel
    from coda.transfer_mesh.topology import Role

    gen = torch.Generator().manual_seed(23)
    t0 = torch.randn(1000, generator=gen).to(torch.bfloat16)
    t1 = torch.randn(800, generator=gen).to(torch.bfloat16)
    mask0 = torch.zeros(1000, dtype=torch.bool)
    mask0[[3, 17, 500]] = True
    mask1 = torch.zeros(800, dtype=torch.bool)
    mask1[[0, 799]] = True
    p0, p1 = bitmap.pack_bools(mask0), bitmap.pack_bools(mask1)
    size0 = 3 * 4 + 3 * 2
    size1 = 2 * 4 + 2 * 2
    ch = TransferMeshChannel(
        master_addr="127.0.0.1",
        addr="127.0.0.1",
        gpu_id=0,
        world_size=1,
        rank=0,
        role=Role.SENDER,
        src_rank=0,
        buffer_size_bytes=max(size0, size1) + 1,
        device="cpu",
        reuse_buffer=True,
        mode="C",
    )
    frames = []
    original = ch._flush_bucket

    def spy(is_end=False, aborted=False):
        payload = (
            ch._buffer[: ch._buffer_offset].clone()
            if ch._buffer is not None and ch._buffer_offset
            else torch.empty(0, dtype=torch.uint8)
        )
        frames.append((payload, list(ch._pending_specs), bool(is_end), bool(aborted)))
        return original(is_end=is_end, aborted=aborted)

    ch._flush_bucket = spy
    entries = [
        ManifestEntry(0, "a", (1000,), "torch.bfloat16"),
        ManifestEntry(1, "b", (800,), "torch.bfloat16"),
    ]
    control = RoundControl(
        sync_mode=SyncMode.DELTA,
        protocol_version=3,
        delta_enabled=True,
        table_epoch=0,
        attempt_id=0,
        base_version=0,
        target_version=1,
        group_epoch=0,
        manifest=entries,
        manifest_digest=manifest_digest(entries),
        plan=bytes([int(TensorEncoding.DELTA_INDEX.value)] * 2),
        tensor_count=2,
    )
    ch.broadcast_round_control(control)
    ch.send_delta_inplace(
        tensor_id=0, name="a", tensor=t0, packed_bitmap=p0, value_count=3,
        encoding=TensorEncoding.DELTA_INDEX,
    )
    ch.send_delta_inplace(
        tensor_id=1, name="b", tensor=t1, packed_bitmap=p1, value_count=2,
        encoding=TensorEncoding.DELTA_INDEX,
    )
    ch.send_end()
    data_frames = [f for f in frames if f[0].numel() > 0]
    assert len(data_frames) == 2
    seen = []
    for payload, specs, is_end, aborted in frames:
        assert not aborted
        for spec in specs:
            if spec.tensor_id == 0:
                idx = payload[spec.bitmap_offset:spec.bitmap_offset + spec.value_count * 4].view(torch.int32)
                vals = payload[spec.value_offset:spec.value_offset + spec.value_count * 2].view(torch.bfloat16)
                assert idx.tolist() == [3, 17, 500]
                assert torch.equal(vals, t0[idx.long()])
            elif spec.tensor_id == 1:
                idx = payload[spec.bitmap_offset:spec.bitmap_offset + spec.value_count * 4].view(torch.int32)
                vals = payload[spec.value_offset:spec.value_offset + spec.value_count * 2].view(torch.bfloat16)
                assert idx.tolist() == [0, 799]
                assert torch.equal(vals, t1[idx.long()])
            seen.append(spec.tensor_id)
    assert seen == [0, 1]
    stats = ch.get_byte_stats()
    assert stats.delta_bytes == size0 + size1
    assert stats.delta_index_bytes == size0 + size1
    assert stats.delta_pos_bytes == 3 * 4 + 2 * 4
    assert stats.delta_val_bytes == 3 * 2 + 2 * 2


def test_round_runner_reports_index_metrics_for_delta_index_round():
    from coda.delta_sync.metrics import merge_weight_sync_metrics
    from coda.delta_sync.plan import build_plan
    from coda.delta_sync.contribution import ContributionTableBuilder, direct_regions
    from coda.delta_sync.reports import WeightSyncReport

    builder = ContributionTableBuilder()
    tid = builder.add_tensor("w", (2048,), torch.bfloat16)
    builder.add_regions(tid, direct_regions(0, 0, (2048,)))
    table = builder.build()
    plan = build_plan(table, [8], dense_fallback_byte_ratio=10.0)
    assert plan.encoding_for(tid) is TensorEncoding.DELTA_INDEX
    from coda.transfer_mesh.protocol import TransferMode
    report = WeightSyncReport(
        rank=0, is_broadcast_source=True, planned_delta=1, mode=TransferMode.C,
        delta_pos_bytes_sent=24, delta_val_bytes_sent=16, delta_bytes_sent=40,
        extra_memory_bytes=0,
    )
    metrics = merge_weight_sync_metrics([report], [])
    assert metrics["weight_sync/sent_delta_pos_GB"] == 24 / 1_000_000_000
    assert metrics["weight_sync/sent_delta_val_GB"] == 16 / 1_000_000_000
    assert metrics["weight_sync/sent_GB"] == 40 / 1_000_000_000


def test_packer_rejects_delta_index_without_inplace_sender():
    from coda.delta_sync.contribution import ContributionTableBuilder, direct_regions
    from coda.delta_sync.pack import StreamingBitmapSource, StreamingWeightPacker
    from coda.delta_sync.plan import build_plan

    builder = ContributionTableBuilder()
    tid = builder.add_tensor("w", (2048,), torch.bfloat16)
    builder.add_regions(tid, direct_regions(0, 0, (2048,)))
    table = builder.build()
    plan = build_plan(table, [4], dense_fallback_byte_ratio=10.0)
    assert plan.encoding_for(tid) is TensorEncoding.DELTA_INDEX
    mask = torch.zeros(2048, dtype=torch.bool)
    mask[[1, 5, 9, 2000]] = True
    packed_local = bitmap.pack_bools(mask)
    source = StreamingBitmapSource(
        table, plan, packed_local, rank=0, world_size=1, reorder_rank=0,
        window_bytes=64,
    )

    class _Sender:
        def __init__(self):
            self.end_called = 0
            self.delta_calls = 0

        def send_delta(self, **kwargs):
            self.delta_calls += 1

        def send_end(self):
            self.end_called += 1

        def send_abort(self, reason=""):
            pass

    import pytest as _pytest
    from coda.delta_sync.plan import PlanMismatchError

    sender = _Sender()
    packer = StreamingWeightPacker(table, plan, source, sender, broadcast_source=True)
    with _pytest.raises(PlanMismatchError, match="send_delta_inplace"):
        packer.run([("w", torch.arange(2048, dtype=torch.bfloat16))])
    assert sender.end_called == 0 and sender.delta_calls == 0
