"""Bitmap primitive bounds, vectorized popcount and device-propagation tests."""

from __future__ import annotations

import pytest
import torch

from coda.delta_sync import bitmap
from coda.delta_sync.contribution import ContributionTableBuilder, direct_regions
from coda.delta_sync.plan import build_plan
from coda.delta_sync.reorder import assemble_bitmaps
from coda.delta_sync.tracker import DeltaBitmapTracker, ShardEntry


def test_pack_unpack_roundtrip_and_tail_mask():
    gen = torch.Generator().manual_seed(5)
    for bits in [0, 1, 7, 8, 9, 31, 32, 33, 100]:
        mask = torch.randint(0, 2, (bits,), generator=gen, dtype=torch.uint8).bool()
        packed = bitmap.pack_bools(mask)
        assert packed.numel() == bitmap.packed_bytes(bits)
        assert bitmap.tail_is_zero(packed, bits)
        assert torch.equal(bitmap.unpack_bools(packed, bits), mask)


@pytest.mark.parametrize(
    "op",
    [
        lambda buf: bitmap.extract_bits(buf, 0, 17),
        lambda buf: bitmap.extract_bits(buf, 9, 8),
        lambda buf: bitmap.extract_bits(buf, 16, 1),
        lambda buf: bitmap.extract_bits(buf, -1, 1),
        lambda buf: bitmap.extract_bits(buf, 0, -1),
        lambda buf: bitmap.or_bits(buf, 0, torch.zeros(1, dtype=torch.uint8), 9),
        lambda buf: bitmap.or_bits(buf, 9, torch.zeros(1, dtype=torch.uint8), 8),
        lambda buf: bitmap.or_bits(buf, 16, torch.zeros(1, dtype=torch.uint8), 1),
        lambda buf: bitmap.or_bits(buf, -1, torch.zeros(1, dtype=torch.uint8), 1),
        lambda buf: bitmap.or_bits(buf, 0, torch.zeros(0, dtype=torch.uint8), 1),
        lambda buf: bitmap.popcount(buf, 17),
        lambda buf: bitmap.popcount(buf, -1),
        lambda buf: bitmap.popcount_range(buf, 0, 17),
        lambda buf: bitmap.popcount_range(buf, 9, 8),
        lambda buf: bitmap.popcount_range(buf, -1, 1),
        lambda buf: bitmap.tail_is_zero(buf, 17),
        lambda buf: bitmap.tail_is_zero(buf, -1),
        lambda buf: bitmap.unpack_bools(buf, 17),
        lambda buf: bitmap.unpack_bools(buf, -1),
        lambda buf: bitmap.copy_bits(
            buf, 0, torch.zeros(2, dtype=torch.uint8), 0, 17
        ),
        lambda buf: bitmap.copy_bits(
            buf, 0, torch.zeros(1, dtype=torch.uint8), 0, 9
        ),
    ],
)
def test_bitmap_operations_reject_out_of_range_access(op):
    buf = torch.zeros(2, dtype=torch.uint8)  # 16 bits
    with pytest.raises(ValueError):
        op(buf)


def _tile_copy_reference(src, src_off, dst, dst_off, length, tile_bits=1000):
    """Old tiled path: extract_bits + or_bits per tile."""
    done = 0
    while done < length:
        chunk = min(tile_bits, length - done)
        tile = bitmap.extract_bits(src, src_off + done, chunk)
        bitmap.or_bits(dst, dst_off + done, tile, chunk)
        done += chunk


def test_copy_bits_into_matches_tiled_path_for_all_offsets_and_lengths():
    gen = torch.Generator().manual_seed(21)
    src_bytes = 512
    src = torch.randint(0, 256, (src_bytes,), generator=gen, dtype=torch.uint8)
    cases = [
        (0, 0, 0),
        (0, 0, 1),
        (0, 0, 7),
        (0, 0, 8),
        (0, 0, 9),
        (0, 0, 1000),
        (3, 5, 17),
        (7, 1, 1),
        (1, 7, 13),
        (6, 2, 8),
        (2, 6, 9),
    ]
    for src_off in range(8):
        for dst_off in range(8):
            for length in (1, 7, 8, 9, 63, 64, 65, 255):
                cases.append((src_off + 3, dst_off, length))
    for src_off, dst_off, length in cases:
        total = dst_off + length
        old_dst = torch.zeros(bitmap.packed_bytes(total) + 2, dtype=torch.uint8)
        _tile_copy_reference(src, src_off, old_dst, dst_off, length, tile_bits=17)
        new_dst = torch.zeros_like(old_dst)
        bitmap.copy_bits_into(src, src_off, new_dst, dst_off, length)
        assert torch.equal(new_dst, old_dst), (src_off, dst_off, length)


def test_copy_bits_into_adjacent_segments_share_boundary_byte():
    gen = torch.Generator().manual_seed(22)
    src = torch.randint(0, 256, (40,), generator=gen, dtype=torch.uint8)
    # Three adjacent segments with different dst bit offsets so they share
    # boundary bytes; copy order must not clobber neighboring bits.
    segs = [(0, 3, 5), (5, 8, 6), (11, 13, 7)]
    old_dst = torch.zeros(8, dtype=torch.uint8)
    new_dst = torch.zeros(8, dtype=torch.uint8)
    for src_off, dst_off, length in segs:
        _tile_copy_reference(src, src_off, old_dst, dst_off, length, tile_bits=3)
        bitmap.copy_bits_into(src, src_off, new_dst, dst_off, length)
    assert torch.equal(new_dst, old_dst)
    # Re-copying a segment is idempotent (OR semantics).
    bitmap.copy_bits_into(src, 5, new_dst, 8, 6)
    assert torch.equal(new_dst, old_dst)


def test_copy_bits_into_long_segment_over_ten_million_bits():
    gen = torch.Generator().manual_seed(23)
    length = 10_000_003
    src = torch.randint(
        0, 256, (bitmap.packed_bytes(length + 11),), generator=gen, dtype=torch.uint8
    )
    dst = torch.zeros(bitmap.packed_bytes(length + 16) + 1, dtype=torch.uint8)
    bitmap.copy_bits_into(src, 11, dst, 5, length)
    expected = bitmap.extract_bits(src, 11, length)
    assert torch.equal(bitmap.extract_bits(dst, 5, length), expected)
    # Bits outside the copied range stay zero.
    outside = torch.ones(dst.numel() * 8, dtype=torch.bool)
    outside[5 : 5 + length] = False
    assert not bool(bitmap.unpack_bools(dst, dst.numel() * 8)[outside].any())


def test_bitmap_edges_at_exact_capacity_are_allowed():
    buf = torch.full((2,), 0xFF, dtype=torch.uint8)
    out = bitmap.extract_bits(buf, 9, 7)
    assert out.tolist() == [0x7F]
    dst = torch.zeros(2, dtype=torch.uint8)
    bitmap.or_bits(dst, 9, torch.tensor([0x7F], dtype=torch.uint8), 7)
    assert dst.tolist() == [0x00, 0xFE]
    assert bitmap.popcount(buf, 16) == 16
    assert bitmap.popcount_range(buf, 1, 15) == 15
    assert bitmap.tail_is_zero(torch.tensor([0x0F], dtype=torch.uint8), 4)


def test_popcount_ranges_matches_scalar_for_random_ranges():
    gen = torch.Generator().manual_seed(7)
    for num_bytes in [1, 2, 3, 17, 64]:
        packed = torch.randint(
            0, 256, (num_bytes,), generator=gen, dtype=torch.uint8
        )
        limit = num_bytes * 8
        count = 40
        starts = torch.randint(0, limit, (count,), generator=gen, dtype=torch.int64)
        max_len = limit - starts
        lengths = (torch.rand(count, generator=gen) * (max_len + 1)).long()
        # Include exact-boundary and zero-length cases.
        starts[0], lengths[0] = 0, limit
        starts[1], lengths[1] = limit - 1, 0
        starts[2], lengths[2] = limit - 3, 3
        got = bitmap.popcount_ranges(packed, starts, lengths)
        expected = torch.tensor(
            [
                bitmap.popcount_range(packed, int(s), int(l))
                for s, l in zip(starts.tolist(), lengths.tolist())
            ],
            dtype=torch.int64,
        )
        assert torch.equal(got, expected)


def test_popcount_ranges_rejects_invalid_ranges():
    packed = torch.zeros(2, dtype=torch.uint8)
    with pytest.raises(ValueError):
        bitmap.popcount_ranges(
            packed, torch.tensor([0]), torch.tensor([17])
        )
    with pytest.raises(ValueError):
        bitmap.popcount_ranges(
            packed, torch.tensor([-1]), torch.tensor([1])
        )
    with pytest.raises(ValueError):
        bitmap.popcount_ranges(
            packed, torch.tensor([0]), torch.tensor([-1])
        )
    empty = bitmap.popcount_ranges(
        packed, torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64)
    )
    assert empty.numel() == 0
    zero = bitmap.popcount_ranges(
        packed, torch.tensor([4]), torch.tensor([0])
    )
    assert zero.tolist() == [0]


def test_internal_buffers_always_receive_explicit_device(monkeypatch):
    seen_devices = []
    orig_zeros = torch.zeros
    orig_empty = torch.empty

    def checked_zeros(*args, **kwargs):
        assert kwargs.get("device") is not None, "torch.zeros without device"
        seen_devices.append(kwargs["device"])
        return orig_zeros(*args, **kwargs)

    def checked_empty(*args, **kwargs):
        assert kwargs.get("device") is not None, "torch.empty without device"
        seen_devices.append(kwargs["device"])
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", checked_zeros)
    monkeypatch.setattr(torch, "empty", checked_empty)

    # Tracker snapshots / post-step temporaries.
    param = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16))

    class _Opt(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {"lr": 0.0})

        def step(self, closure=None):
            with torch.no_grad():
                for group in self.param_groups:
                    for p in group["params"]:
                        p.add_(1)
            return None

    optimizer = _Opt([param])
    entry = ShardEntry(
        shard_id=0,
        optimizer_shard=param,
        gbuf_idx=0,
        bucket_id=0,
        gbuf_local_range=(0, 4),
        param_range=(0, 4),
        view_dtype=torch.int16,
    )
    tracker = DeltaBitmapTracker(optimizer, [entry])
    tracker.begin_step()
    optimizer.step()
    tracker.end_step(True)

    # Reorder buffers and sink masks.
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("x", (16,), torch.bfloat16)
    builder.add_regions(tid, direct_regions(0, 0, (16,)))
    table = builder.build()
    plan = build_plan(
        table, global_counts=[1], dense_fallback_byte_ratio=10.0
    )
    local = bitmap.pack_bools(
        torch.tensor([True, False] * 8, dtype=torch.bool)
    )
    packed, counts = assemble_bitmaps(
        table, plan, {0: local}, window_bytes=2, tile_bits=8
    )
    assert counts[tid] == 8
    assert torch.equal(bitmap.unpack_bools(packed[tid], 16), bitmap.unpack_bools(local, 16))
    assert seen_devices
    assert all(device.type == "cpu" for device in seen_devices)


def test_all_reduce_decision_inputs_respects_requested_device(monkeypatch):
    from coda.delta_sync import plan as plan_mod

    captured = {}
    orig_zeros = torch.zeros

    def capture_zeros(*args, **kwargs):
        captured["device"] = kwargs.get("device")
        return orig_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", capture_zeros)
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("x", (4,), torch.bfloat16)
    builder.add_regions(tid, direct_regions(0, 0, (4,)))
    table = builder.build()
    plan_mod.all_reduce_decision_inputs(
        table,
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([False]),
        False,
        device=torch.device("cpu"),
    )
    assert captured["device"] == torch.device("cpu")


@pytest.mark.parametrize("chunk_bytes", [1, 7, 16, 64])
def test_popcount_ranges_chunked_matches_scalar_across_chunk_boundaries(
    monkeypatch, chunk_bytes
):
    monkeypatch.setattr(bitmap, "_POPCOUNT_CHUNK_BYTES", chunk_bytes)
    gen = torch.Generator().manual_seed(19 + chunk_bytes)
    num_bytes = 257
    packed = torch.randint(0, 256, (num_bytes,), generator=gen, dtype=torch.uint8)
    limit = num_bytes * 8
    count = 120
    starts = torch.randint(0, limit, (count,), generator=gen, dtype=torch.int64)
    lengths = (
        torch.rand(count, generator=gen) * (limit - starts + 1)
    ).long()
    # Force intervals that cross single or multiple chunk boundaries and cover
    # the whole bitmap.
    starts[0], lengths[0] = 0, limit
    starts[1], lengths[1] = chunk_bytes * 8 - 3, chunk_bytes * 8 + 11
    starts[2], lengths[2] = chunk_bytes * 8, chunk_bytes * 8 * 2
    starts = starts.clamp(max=limit - 1)
    lengths = lengths.clamp(max=limit - starts)
    got = bitmap.popcount_ranges(packed, starts, lengths)
    expected = torch.tensor(
        [
            bitmap.popcount_range(packed, int(s), int(l))
            for s, l in zip(starts.tolist(), lengths.tolist())
        ],
        dtype=torch.int64,
    )
    assert torch.equal(got, expected)


def test_popcount_table_cached_per_device_after_cold_start(monkeypatch):
    import coda.delta_sync.bitmap as bm

    class _Proxy:
        def __init__(self, real):
            self.real = real
            self.to_calls = 0

        def to(self, *args, **kwargs):
            self.to_calls += 1
            return self.real.to(*args, **kwargs)

    proxy = _Proxy(bm._POPCOUNT_TABLE)
    monkeypatch.setattr(bm, "_POPCOUNT_TABLE", proxy)
    bm._POPCOUNT_TABLE_CACHE.clear()
    gen = torch.Generator().manual_seed(41)
    packed = torch.randint(0, 256, (128,), generator=gen, dtype=torch.uint8)
    bit_length = packed.numel() * 8
    # Cold start initializes the cached int64 table once.
    bm.popcount_device(packed, bit_length)
    cold_calls = proxy.to_calls
    assert cold_calls == 1
    starts = torch.tensor([0, 17, 300], dtype=torch.int64)
    lengths = torch.tensor([bit_length, 200, 500], dtype=torch.int64)
    for chunk_bytes in (1, 4, 16, 64):
        monkeypatch.setattr(bm, "_POPCOUNT_CHUNK_BYTES", chunk_bytes)
        bm.popcount_and_tail_ok(packed, bit_length)
        bm.popcount_ranges(
            packed, torch.tensor([5]), torch.tensor([bit_length - 10])
        )
        bm.popcount_ranges(packed, starts, lengths)
    assert proxy.to_calls == cold_calls
