"""Tests for windowed streaming bitmap reorder."""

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
from coda.delta_sync.plan import build_plan
from coda.delta_sync.reorder import (
    DEFAULT_WINDOW_BYTES,
    PackedBitmapSink,
    assemble_bitmaps,
    plan_windows,
    reorder_windows,
    reorder_windows_distributed,
)
from coda.delta_sync.types import TensorEncoding


def _random_bitmap(bit_length: int, generator: torch.Generator) -> torch.Tensor:
    bits = torch.randint(
        0, 2, (bit_length,), generator=generator, dtype=torch.uint8
    ).bool()
    return bitmap.pack_bools(bits)


def _delta_plan(table: ContributionTable):
    return build_plan(
        table,
        global_counts=[1] * table.tensor_count,
        dense_fallback_byte_ratio=10.0,
    )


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


def _fixture_rank_bitmaps(seed: int = 0) -> dict[int, torch.Tensor]:
    # Required lengths: rank0 row offset3 len12 + direct offset2 len35 -> 37;
    # rank1 row offset3 len12 -> 15; rank2 gate/up offsets 1..25 -> 25.
    lengths = {0: 42, 1: 20, 2: 30}
    return {
        rank: _random_bitmap(bits, torch.Generator().manual_seed(seed + rank + 17))
        for rank, bits in lengths.items()
    }


def _fixture_reference(rank_bitmaps: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
    """Independent expected layout for the fixture (no production geometry)."""
    rank_bools = {
        rank: bitmap.unpack_bools(packed, packed.numel() * 8)
        for rank, packed in rank_bitmaps.items()
    }
    out: dict[int, torch.Tensor] = {}
    # Row-parallel (6,4), TP2 cols: rank r holds local (6,2) flat at offset 3.
    row = torch.zeros(6, 4, dtype=torch.bool)
    for r in range(2):
        local = rank_bools[r][3 : 3 + 12].reshape(6, 2)
        row[:, r * 2 : (r + 1) * 2] = local
    out[0] = row.reshape(-1)
    # Direct (7,5) at rank0 local offset 2.
    out[1] = rank_bools[0][2 : 2 + 35]
    # GatedMLP gate/up each (4,3), rank2 offsets 1 and 13.
    out[2] = rank_bools[2][1:13].clone()
    out[3] = rank_bools[2][13:25].clone()
    return out


@pytest.mark.parametrize("window_bytes", [DEFAULT_WINDOW_BYTES, 1, 2, 3, 5, 8, 17])
def test_windowed_reorder_matches_independent_layout_at_any_window_size(
    window_bytes: int,
):
    table = _table_fixture()
    plan = _delta_plan(table)
    rank_bitmaps = _fixture_rank_bitmaps(seed=3)
    reference = _fixture_reference(rank_bitmaps)
    windows = plan_windows(table, plan, window_bytes=window_bytes)
    sink = PackedBitmapSink(table)
    counts, _stats = reorder_windows(
        table, windows, rank_bitmaps, sink=sink, tile_bits=32
    )
    for tensor_id in range(table.tensor_count):
        packed = sink.packed_bitmap(tensor_id)
        got = bitmap.unpack_bools(packed, table.tensor(tensor_id).numel)
        assert torch.equal(got, reference[tensor_id]), f"tensor {tensor_id}"
        assert counts.get(tensor_id, 0) == int(reference[tensor_id].sum().item())


def test_streaming_source_production_sink_matches_dense_reference_with_strided_boxes():
    """TP>1 row-split boxes (strided HF layout) through the production sink."""
    from coda.delta_sync.contribution import sharded_regions
    from coda.delta_sync.pack import StreamingBitmapSource

    rows, cols = 6, 4
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("w", (rows, cols), torch.bfloat16)
    # Both TP column shards live on rank 0: two strided boxes in one local bitmap.
    for tp_rank in range(2):
        builder.add_regions(
            tid,
            sharded_regions(
                rank=0,
                local_bit_offset=tp_rank * rows * (cols // 2),
                hf_shape=(rows, cols),
                shard_dim=1,
                tp_rank=tp_rank,
                tp_size=2,
            ),
        )
    table = builder.build(local_bit_lengths={0: rows * cols})
    plan = _delta_plan(table)
    gen = torch.Generator().manual_seed(5)
    rank_bitmap = _random_bitmap(rows * cols, gen)
    # Reorder: local bits are [shard0 rows][shard1 rows]; HF layout is row-major.
    shard0 = bitmap.unpack_bools(rank_bitmap, rows * cols)[: rows * cols // 2].reshape(rows, cols // 2)
    shard1 = bitmap.unpack_bools(rank_bitmap, rows * cols)[rows * cols // 2 :].reshape(rows, cols // 2)
    expected = torch.cat([shard0, shard1], dim=1).reshape(-1)

    dense_sink = PackedBitmapSink(table)
    dense_counts, _ = reorder_windows(
        table, plan_windows(table, plan, window_bytes=3),
        {0: rank_bitmap}, sink=dense_sink, tile_bits=8,
    )
    source = StreamingBitmapSource(
        table,
        plan,
        rank_bitmap,
        rank=0,
        world_size=1,
        reorder_rank=0,
        window_bytes=3,
        tile_bits=8,
    )
    got = source.bitmap_for(tid)
    counts, _stats = source.finish()
    assert torch.equal(bitmap.unpack_bools(got, rows * cols), expected)
    assert torch.equal(got, dense_sink.packed_bitmap(tid))
    assert counts[tid] == dense_counts[tid] == int(expected.sum().item())


def test_plan_windows_is_lazy_and_covers_only_delta_tensors():
    table = _table_fixture()
    # Tensor 0: DELTA, tensor 1: FULL flag, tensor 2: SKIP, tensor 3: DELTA.
    plan = build_plan(
        table,
        global_counts=[2, 1, 0, 2],
        global_full_flags=[False, True, False, False],
        dense_fallback_byte_ratio=10.0,
    )
    assert plan.encoding_for(0) is TensorEncoding.DELTA
    assert plan.encoding_for(1) is TensorEncoding.FULL
    assert plan.encoding_for(2) is TensorEncoding.SKIP
    assert plan.encoding_for(3) is TensorEncoding.DELTA
    window_plan = plan_windows(table, plan, window_bytes=4)
    assert not isinstance(window_plan, (list, tuple))
    windows = list(window_plan)
    assert windows
    seen_tids = {
        block.tensor_id for window in windows for block in window.blocks
    }
    assert seen_tids == {0, 3}
    # Re-iteration yields the same deterministic windows.
    assert list(window_plan) == windows
    for window in windows:
        assert 0 < window.payload_bytes() <= 4


def test_plan_windows_total_bits_match_delta_tensors():
    table = _table_fixture()
    plan = _delta_plan(table)
    windows = list(plan_windows(table, plan, window_bytes=4))
    assert len(windows) >= 3
    represented: dict[int, int] = {}
    for window in windows:
        assert 0 < window.payload_bytes() <= 4
        for block in window.blocks:
            represented[block.tensor_id] = (
                represented.get(block.tensor_id, 0) + block.bit_length
            )
    for tensor_id in range(table.tensor_count):
        assert represented[tensor_id] == table.tensor(tensor_id).numel


def test_single_large_tensor_spans_multiple_windows():
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("big", (300,), torch.bfloat16)
    builder.add_regions(tid, direct_regions(0, 0, (300,)))
    table = builder.build()
    plan = _delta_plan(table)
    gen = torch.Generator().manual_seed(11)
    rank_bitmaps = {0: _random_bitmap(300, gen)}
    reference = bitmap.unpack_bools(rank_bitmaps[0], 300)
    windows = list(plan_windows(table, plan, window_bytes=8))
    assert len(windows) >= 5
    packed, counts = assemble_bitmaps(table, plan, rank_bitmaps, window_bytes=8)
    assert torch.equal(bitmap.unpack_bools(packed[tid], 300), reference)
    assert counts[tid] == int(reference.sum().item())


def test_zero_length_participants_and_unused_rank_bitmap_missing():
    builder = ContributionTableBuilder()
    tid_a = builder.add_tensor("a", (5,), torch.bfloat16)
    builder.add_regions(tid_a, direct_regions(0, 0, (5,)))
    tid_b = builder.add_tensor("b", (3,), torch.bfloat16)
    builder.add_regions(tid_b, direct_regions(2, 0, (3,)))
    table = builder.build()
    plan = _delta_plan(table)
    gen = torch.Generator().manual_seed(12)
    rank_bitmaps = {0: _random_bitmap(5, gen), 2: _random_bitmap(3, gen)}
    windows = plan_windows(table, plan, window_bytes=1)
    packed, counts = assemble_bitmaps(
        table, plan, rank_bitmaps, window_bytes=1, tile_bits=8
    )
    reference = {
        tid_a: bitmap.unpack_bools(rank_bitmaps[0], 5),
        tid_b: bitmap.unpack_bools(rank_bitmaps[2], 3),
    }
    assert torch.equal(bitmap.unpack_bools(packed[tid_a], 5), reference[tid_a])
    assert torch.equal(bitmap.unpack_bools(packed[tid_b], 3), reference[tid_b])
    assert counts[tid_a] == int(reference[tid_a].sum().item())
    assert counts[tid_b] == int(reference[tid_b].sum().item())
    assert list(windows)  # lazy plan remains usable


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
    plan = _delta_plan(table)
    raw = torch.ones(3, dtype=torch.uint8) * 0xFF
    packed, counts = assemble_bitmaps(table, plan, {0: raw}, window_bytes=2, tile_bits=8)
    expected = torch.tensor([True] * 5)
    assert torch.equal(bitmap.unpack_bools(packed[tid], 5), expected)
    assert counts[tid] == 5
    assert bitmap.tail_is_zero(packed[tid], 5)
    assert packed[tid].tolist() == [0b00011111]


def test_modeled_peak_temporary_memory_bounded_by_segment_and_window():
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
    plan = _delta_plan(table)
    gen = torch.Generator().manual_seed(13)
    rank_bitmaps = {rank: _random_bitmap(2048, gen) for rank in range(2)}
    window_bytes = 256
    windows = plan_windows(table, plan, window_bytes=window_bytes)
    sink = PackedBitmapSink(table)
    counts, stats = reorder_windows(
        table, windows, rank_bitmaps, sink=sink, tile_bits=64
    )
    assert stats.max_window_bytes <= window_bytes
    # CPU / pure-torch reference path bound: window buffer plus one whole-segment
    # copy (modeled as 12x the segment bytes).  The CUDA Triton path holds no
    # copy temporaries at all, so its real peak only includes the buffer.
    assert stats.modeled_peak_temp_bytes <= 13 * window_bytes
    ref = torch.zeros(64, 64, dtype=torch.bool)
    for rank in range(2):
        local = bitmap.unpack_bools(rank_bitmaps[rank], 2048).reshape(32, 64)
        ref[rank * 32 : (rank + 1) * 32] = local
    assert torch.equal(
        bitmap.unpack_bools(sink.packed_bitmap(tid), 4096), ref.reshape(-1)
    )
    assert counts[tid] == int(ref.sum().item())


def test_empty_windows_return_zero_counts():
    table = _table_fixture()
    counts, stats = reorder_windows(table, (), {})
    assert counts == {}
    assert stats.windows == 0 and stats.total_payload_bytes == 0
    assert stats.modeled_peak_temp_bytes == 0


# ---------------------------------------------------------------------------
# Multi-process Gloo tests (default group and subgroup with non-identity ranks)
# ---------------------------------------------------------------------------
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _dist_table() -> ContributionTable:
    builder = ContributionTableBuilder()
    tid_a = builder.add_tensor("a", (4, 4), torch.bfloat16)
    for rank in range(2):
        builder.add_regions(
            tid_a,
            sharded_regions(
                rank=rank,
                local_bit_offset=2,
                hf_shape=(4, 4),
                shard_dim=1,
                tp_rank=rank,
                tp_size=2,
            ),
        )
    tid_b = builder.add_tensor("b", (7,), torch.float32)
    builder.add_regions(tid_b, direct_regions(1, 4, (7,)))
    return builder.build()


def _dist_rank_bitmaps(table: ContributionTable) -> dict[int, torch.Tensor]:
    lengths = table.required_rank_bit_lengths()
    return {
        rank: _random_bitmap(bits + 3, torch.Generator().manual_seed(100 + rank))
        for rank, bits in lengths.items()
    }


def _dist_reference(table, rank_bitmaps):
    bools = {
        rank: bitmap.unpack_bools(packed, packed.numel() * 8)
        for rank, packed in rank_bitmaps.items()
    }
    outs = {}
    # a: row-parallel (4,4) TP2 cols, rank r local offset 2 length 8.
    a = torch.zeros(4, 4, dtype=torch.bool)
    for rank in range(2):
        if rank not in bools:
            continue
        a[:, rank * 2 : (rank + 1) * 2] = bools[rank][2:10].reshape(4, 2)
    outs[0] = a.reshape(-1)
    outs[1] = bools[1][4:11] if 1 in bools else torch.zeros(7, dtype=torch.bool)
    return outs


def _dist_worker(rank, world_size, port, window_bytes, members, queue):
    try:
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=world_size,
        )
        if members is not None:
            group = dist.new_group(ranks=members)
        else:
            group = None
        is_member = members is None or rank in members
        if not is_member:
            # Keep the default-process-group TCPStore alive until every
            # subgroup member has finished creating and using its group.
            dist.barrier()
            dist.barrier()
            queue.put({"rank": rank, "ok": True, "skipped": True})
            dist.destroy_process_group()
            return
        if group is not None:
            dist.barrier()
        local_rank = dist.get_rank(group) if group is not None else rank
        local_world = len(members) if members is not None else world_size
        # Precondition for a fresh group: one full-group collective on the
        # same group before any partial batch_isend_irecv window transfer.
        dist.barrier(group=group)
        table = _dist_table()
        plan = _delta_plan(table)
        rank_bitmaps = _dist_rank_bitmaps(table)
        local_bitmap = rank_bitmaps.get(local_rank, bitmap.empty_bitmap(1))
        windows = plan_windows(table, plan, window_bytes=window_bytes)
        sink = PackedBitmapSink(table) if local_rank == 0 else None
        result = reorder_windows_distributed(
            table,
            windows,
            local_bitmap,
            rank=local_rank,
            world_size=local_world,
            reorder_rank=0,
            group=group,
            sink=sink,
            tile_bits=8,
        )
        payload = {"rank": rank, "local_rank": local_rank, "ok": True}
        if result is not None:
            counts, stats = result
            payload["counts"] = counts
            payload["modeled_peak"] = stats.modeled_peak_temp_bytes
            payload["max_window"] = stats.max_window_bytes
            payload["windows"] = stats.windows
            payload["bitmaps"] = {
                tid: sink.packed_bitmap(tid).tolist() for tid in sink.masks
            }
        if group is not None:
            dist.barrier()
        queue.put(payload)
        dist.destroy_process_group()
    except Exception as exc:  # pragma: no cover
        import traceback

        queue.put(
            {"rank": rank, "ok": False, "error": str(exc), "tb": traceback.format_exc()}
        )


def _run_dist(world_size, window_bytes, members=None, timeout=60):
    port = _free_port()
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_dist_worker,
            args=(rank, world_size, port, window_bytes, members, queue),
            daemon=True,
        )
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    results = []
    try:
        for _ in range(world_size):
            try:
                results.append(queue.get(timeout=timeout))
            except queue_module.Empty:
                pytest.fail(
                    f"distributed reorder timed out after {timeout}s (members={members})"
                )
        for proc in procs:
            proc.join(timeout=10)
            assert proc.exitcode == 0, f"worker exitcode {proc.exitcode}"
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
    for item in results:
        if not item.get("ok"):
            pytest.fail(f"rank {item['rank']} failed: {item['error']}\n{item['tb']}")
    return results


def _check_dist_result(table, results, window_bytes):
    rank0 = next(item for item in results if item.get("local_rank") == 0)
    rank_bitmaps = _dist_rank_bitmaps(table)
    present = {entry.rank for entry in table.local_intervals}
    ref_inputs = {r: rank_bitmaps[r] for r in present}
    reference = _dist_reference(table, ref_inputs)
    for tid in range(table.tensor_count):
        if tid not in rank0["bitmaps"]:
            assert torch.all(reference[tid] == 0)
            continue
        got = torch.tensor(rank0["bitmaps"][tid], dtype=torch.uint8)
        assert torch.equal(
            bitmap.unpack_bools(got, table.tensor(tid).numel), reference[tid]
        )
    assert rank0["max_window"] <= window_bytes
    assert rank0["windows"] >= 2


@pytest.mark.parametrize("world_size,window_bytes", [(2, 1), (3, 1)])
def test_distributed_gloo_default_group_reorder(world_size: int, window_bytes: int):
    results = _run_dist(world_size, window_bytes)
    _check_dist_result(_dist_table(), results, window_bytes)


@pytest.mark.parametrize("members", [[1, 3], [3, 1, 2]])
def test_distributed_gloo_subgroup_non_identity_ranks(members):
    # 1-byte windows force >= 3 windows: the first has only the local reorder
    # rank's contribution, the next ones only a remote rank's contribution,
    # and the 3-member subgroup includes a permanently empty contributor rank.
    results = _run_dist(4, 1, members=members)
    member_results = [r for r in results if not r.get("skipped")]
    assert len(member_results) == len(members)
    _check_dist_result(_dist_table(), member_results, 1)
    # Gloo assigns group-local rank 0 to the lowest global rank in the
    # subgroup; all of these members are non-zero global ranks.
    rank0 = next(r for r in member_results if r["local_rank"] == 0)
    assert rank0["rank"] == sorted(members)[0]
    assert rank0["rank"] != 0
    if len(members) > 2:
        assert 2 not in {entry.rank for entry in _dist_table().local_intervals}


def test_dist_window_layout_first_local_next_remote_and_empty_rank():
    table = _dist_table()
    plan = _delta_plan(table)
    windows = list(plan_windows(table, plan, window_bytes=1))
    assert len(windows) >= 3
    assert {block.rank for block in windows[0].blocks} == {0}
    for window in windows[1:]:
        assert {block.rank for block in window.blocks} == {1}
    assert {entry.rank for entry in table.local_intervals} == {0, 1}


def test_reorder_entries_reject_nonpositive_tile_bits_and_missing_sink():
    table = _table_fixture()
    plan = _delta_plan(table)
    windows = list(plan_windows(table, plan, window_bytes=4))
    rank_bitmap = bitmap.empty_bitmap(1)
    with pytest.raises(ValueError, match="tile_bits"):
        reorder_windows(table, windows, {0: rank_bitmap}, tile_bits=0)
    for bad_tile_bits in (0, -1):
        with pytest.raises(ValueError, match="tile_bits"):
            reorder_windows_distributed(
                table,
                windows,
                rank_bitmap,
                rank=0,
                world_size=1,
                sink=PackedBitmapSink(table),
                tile_bits=bad_tile_bits,
            )
    with pytest.raises(ValueError, match="sink"):
        reorder_windows_distributed(
            table,
            windows,
            rank_bitmap,
            rank=0,
            world_size=1,
            sink=None,
            tile_bits=8,
        )
