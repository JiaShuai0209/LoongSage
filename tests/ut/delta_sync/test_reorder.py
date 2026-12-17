"""Tests for windowed streaming bitmap reorder.

The reference reorder uses an explicit per-element boolean copy from the same
``ContributionTable`` geometry; the production path moves packed bit tiles
through byte-bounded windows, including with multi-process Gloo point-to-point
gathers.
"""

from __future__ import annotations

import multiprocessing as mp
import queue as queue_module
import socket

import pytest
import torch
import torch.distributed as dist

from coda.delta_sync import bitmap
from coda.delta_sync.contribution import (
    BitRegion,
    ContributionTable,
    ContributionTableBuilder,
    direct_regions,
    gated_mlp_regions,
    sharded_regions,
)
from coda.delta_sync.reorder import (
    DEFAULT_WINDOW_BYTES,
    PackedBitmapSink,
    assemble_bitmaps,
    plan_windows,
    reorder_windows,
    reorder_windows_distributed,
)


def _random_bitmap(bit_length: int, generator: torch.Generator) -> torch.Tensor:
    bits = torch.randint(
        0, 2, (bit_length,), generator=generator, dtype=torch.uint8
    ).bool()
    return bitmap.pack_bools(bits)


def _reference_bools(
    table: ContributionTable,
    rank_bitmaps: dict[int, torch.Tensor],
) -> dict[int, torch.Tensor]:
    rank_bools = {
        rank: bitmap.unpack_bools(packed, packed.numel() * 8)
        for rank, packed in rank_bitmaps.items()
    }
    out: dict[int, torch.Tensor] = {}
    for tensor_id in range(table.tensor_count):
        spec = table.tensor(tensor_id)
        result = torch.zeros(spec.numel, dtype=torch.bool)
        for rank, local_offset, hf_offset, length in table.iter_contiguous_blocks(
            tensor_id
        ):
            result[hf_offset : hf_offset + length] = rank_bools[rank][
                local_offset : local_offset + length
            ]
        out[tensor_id] = result
    return out


def _table_fixture() -> ContributionTable:
    builder = ContributionTableBuilder()
    shape_a = (6, 4)
    tid_a = builder.add_tensor("row_parallel.weight", shape_a, torch.bfloat16)
    for tp_rank in range(2):
        builder.add_regions(
            tid_a,
            sharded_regions(
                rank=tp_rank,
                local_bit_offset=3,
                hf_shape=shape_a,
                shard_dim=1,
                tp_rank=tp_rank,
                tp_size=2,
            ),
        )
    shape_b = (7, 5)
    tid_b = builder.add_tensor("direct.weight", shape_b, torch.float32)
    builder.add_regions(tid_b, direct_regions(0, 2, shape_b))
    gate_shape = (4, 3)
    tid_gate = builder.add_tensor("gate_proj.weight", gate_shape, torch.bfloat16)
    tid_up = builder.add_tensor("up_proj.weight", gate_shape, torch.bfloat16)
    gate_regions, up_regions = gated_mlp_regions(
        rank=2,
        local_bit_offset=1,
        gate_shape=gate_shape,
        up_shape=gate_shape,
        tp_rank=0,
        tp_size=1,
    )
    builder.add_regions(tid_gate, gate_regions)
    builder.add_regions(tid_up, up_regions)
    return builder.build()


def _rank_bitmaps_for(table: ContributionTable, seed: int = 0) -> dict[int, torch.Tensor]:
    lengths = table.required_rank_bit_lengths()
    out = {}
    for rank, bits in sorted(lengths.items()):
        generator = torch.Generator().manual_seed(seed + rank + 17)
        out[rank] = _random_bitmap(bits + 5, generator)
    return out


@pytest.mark.parametrize("window_bytes", [DEFAULT_WINDOW_BYTES, 1, 2, 3, 5, 8, 17])
def test_windowed_reorder_matches_bool_reference_at_any_window_size(window_bytes: int):
    table = _table_fixture()
    rank_bitmaps = _rank_bitmaps_for(table, seed=3)
    reference = _reference_bools(table, rank_bitmaps)
    windows = plan_windows(table, window_bytes=window_bytes)
    assert all(window.payload_bytes() <= window_bytes for window in windows)
    sink = PackedBitmapSink(table)
    counts, _stats = reorder_windows(
        table, windows, rank_bitmaps, sink=sink, tile_bits=32
    )
    for tensor_id in range(table.tensor_count):
        packed = sink.packed_bitmap(tensor_id)
        got = bitmap.unpack_bools(packed, table.tensor(tensor_id).numel)
        assert torch.equal(got, reference[tensor_id]), f"tensor {tensor_id}"
        assert counts.get(tensor_id, 0) == int(reference[tensor_id].sum().item())


def test_plan_windows_covers_every_tensor_without_losing_bits():
    table = _table_fixture()
    windows = plan_windows(table, window_bytes=4)
    assert len(windows) > 3
    represented: dict[int, int] = {}
    for window in windows:
        assert 0 < window.payload_bytes() <= 4
        for block in window.blocks:
            represented[block.tensor_id] = (
                represented.get(block.tensor_id, 0) + block.bit_length
            )
    for tensor_id in range(table.tensor_count):
        assert represented[tensor_id] == table.tensor(tensor_id).numel
    assert plan_windows(table, window_bytes=4) == windows


def test_single_large_tensor_spans_multiple_windows():
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("big", (300,), torch.bfloat16)
    builder.add_regions(tid, direct_regions(0, 0, (300,)))
    table = builder.build()
    gen = torch.Generator().manual_seed(11)
    rank_bitmaps = {0: _random_bitmap(300, gen)}
    reference = _reference_bools(table, rank_bitmaps)[tid]
    windows = plan_windows(table, window_bytes=8)
    assert len(windows) >= 5
    packed, counts = assemble_bitmaps(table, rank_bitmaps, window_bytes=8)
    assert torch.equal(bitmap.unpack_bools(packed[tid], 300), reference)
    assert counts[tid] == int(reference.sum().item())


def test_zero_length_participants_and_unused_rank_bitmap_missing():
    builder = ContributionTableBuilder()
    tid_a = builder.add_tensor("a", (5,), torch.bfloat16)
    builder.add_regions(tid_a, direct_regions(0, 0, (5,)))
    tid_b = builder.add_tensor("b", (3,), torch.bfloat16)
    builder.add_regions(tid_b, direct_regions(2, 0, (3,)))
    table = builder.build()
    gen = torch.Generator().manual_seed(12)
    rank_bitmaps = {0: _random_bitmap(5, gen), 2: _random_bitmap(3, gen)}
    packed, counts = assemble_bitmaps(table, rank_bitmaps, window_bytes=1, tile_bits=8)
    reference = _reference_bools(table, rank_bitmaps)
    assert torch.equal(bitmap.unpack_bools(packed[tid_a], 5), reference[tid_a])
    assert torch.equal(bitmap.unpack_bools(packed[tid_b], 3), reference[tid_b])
    assert counts[tid_a] == int(reference[tid_a].sum().item())
    assert counts[tid_b] == int(reference[tid_b].sum().item())


def test_tail_padding_bits_and_tail_byte_bits_are_trimmed():
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("t", (5,), torch.bfloat16)
    builder.add_regions(
        tid,
        (
            BitRegion(
                rank=0,
                local_bit_offset=3,
                hf_bit_offset=0,
                dims=(5,),
                local_strides=(1,),
                hf_strides=(1,),
            ),
        ),
    )
    table = builder.build()
    raw = torch.ones(3, dtype=torch.uint8) * 0xFF  # 24 local bits all set
    packed, counts = assemble_bitmaps(table, {0: raw}, window_bytes=2, tile_bits=8)
    expected = torch.tensor([True] * 5)
    assert torch.equal(bitmap.unpack_bools(packed[tid], 5), expected)
    assert counts[tid] == 5
    assert bitmap.tail_is_zero(packed[tid], 5)
    assert packed[tid].tolist() == [0b00011111]


def test_peak_temporary_memory_stays_within_three_windows():
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("w", (64, 64), torch.bfloat16)
    for rank in range(2):
        builder.add_regions(
            tid,
            sharded_regions(
                rank=rank,
                local_bit_offset=0,
                hf_shape=(64, 64),
                shard_dim=0,
                tp_rank=rank,
                tp_size=2,
            ),
        )
    table = builder.build()
    gen = torch.Generator().manual_seed(13)
    rank_bitmaps = {rank: _random_bitmap(2048, gen) for rank in range(2)}
    window_bytes = 256
    windows = plan_windows(table, window_bytes=window_bytes)
    sink = PackedBitmapSink(table)
    counts, stats = reorder_windows(
        table, windows, rank_bitmaps, sink=sink, tile_bits=256
    )
    assert stats.max_window_bytes <= window_bytes
    assert stats.peak_temp_bytes <= 3 * window_bytes
    reference = _reference_bools(table, rank_bitmaps)
    assert torch.equal(
        bitmap.unpack_bools(sink.packed_bitmap(tid), 4096), reference[tid]
    )
    assert counts[tid] == int(reference[tid].sum().item())


def test_empty_windows_return_zero_counts():
    table = _table_fixture()
    counts, stats = reorder_windows(table, (), {})
    assert counts == {}
    assert stats.windows == 0 and stats.total_payload_bytes == 0


# ---------------------------------------------------------------------------
# Multi-process Gloo point-to-point gather
# ---------------------------------------------------------------------------
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _dist_table() -> ContributionTable:
    builder = ContributionTableBuilder()
    tid_a = builder.add_tensor("a", (12, 3), torch.bfloat16)
    for rank in range(2):
        builder.add_regions(
            tid_a,
            sharded_regions(
                rank=rank,
                local_bit_offset=2,
                hf_shape=(12, 3),
                shard_dim=0,
                tp_rank=rank,
                tp_size=2,
            ),
        )
    tid_b = builder.add_tensor("b", (7,), torch.float32)
    builder.add_regions(tid_b, direct_regions(1, 24, (7,)))
    return builder.build()


def _dist_rank_bitmaps(table: ContributionTable) -> dict[int, torch.Tensor]:
    lengths = table.required_rank_bit_lengths()
    return {
        rank: _random_bitmap(bits + 3, torch.Generator().manual_seed(100 + rank))
        for rank, bits in lengths.items()
    }


def _dist_reorder_worker(rank, world_size, port, window_bytes, queue):
    try:
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=world_size,
        )
        table = _dist_table()
        rank_bitmaps = _dist_rank_bitmaps(table)
        local_bitmap = rank_bitmaps.get(rank, bitmap.empty_bitmap(1))
        windows = plan_windows(table, window_bytes=window_bytes)
        sink = PackedBitmapSink(table) if rank == 0 else None
        result = reorder_windows_distributed(
            table,
            windows,
            local_bitmap,
            rank=rank,
            world_size=world_size,
            reorder_rank=0,
            sink=sink,
            tile_bits=8,
        )
        payload = {"rank": rank, "ok": True}
        if result is not None:
            counts, stats = result
            payload["counts"] = counts
            payload["peak"] = stats.peak_temp_bytes
            payload["max_window"] = stats.max_window_bytes
            assert sink is not None
            payload["bitmaps"] = {
                tid: tensor.tolist() for tid, tensor in sink.bitmaps.items()
            }
        queue.put(payload)
        dist.destroy_process_group()
    except Exception as exc:  # pragma: no cover
        import traceback

        queue.put(
            {"rank": rank, "ok": False, "error": str(exc), "tb": traceback.format_exc()}
        )


def _drain(queue, count):
    results = []
    for _ in range(count):
        try:
            results.append(queue.get(timeout=60))
        except queue_module.Empty:
            pytest.fail("distributed reorder worker timed out")
    return results


@pytest.mark.parametrize("world_size,window_bytes", [(2, 4), (3, 8)])
def test_distributed_gloo_reorder_matches_reference(world_size: int, window_bytes: int):
    port = _free_port()
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_dist_reorder_worker,
            args=(rank, world_size, port, window_bytes, queue),
        )
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    results = _drain(queue, world_size)
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0
    for item in results:
        if not item["ok"]:
            pytest.fail(f"rank {item['rank']} failed: {item['error']}\n{item['tb']}")
    rank0 = next(item for item in results if item["rank"] == 0)
    table = _dist_table()
    rank_bitmaps = _dist_rank_bitmaps(table)
    # Remove bitmaps for ranks absent from the table (world_size=3 has empty rank 2).
    rank_bitmaps = {r: t for r, t in rank_bitmaps.items() if r < 2}
    reference = _reference_bools(table, rank_bitmaps)
    for tensor_id in range(table.tensor_count):
        got = torch.tensor(rank0["bitmaps"][tensor_id], dtype=torch.uint8)
        assert torch.equal(
            bitmap.unpack_bools(got, table.tensor(tensor_id).numel),
            reference[tensor_id],
        )
        assert rank0["counts"].get(tensor_id, 0) == int(
            reference[tensor_id].sum().item()
        )
    assert rank0["max_window"] <= window_bytes
    assert rank0["peak"] <= 3 * window_bytes
