"""CPU reference tests for the T2 bitmap kernels and sender paths."""

from __future__ import annotations

import pytest
import torch

from coda.delta_sync import bitmap, kernels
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
