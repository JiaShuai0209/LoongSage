"""End-to-end M-A pipeline: tracker -> contribution table -> plan -> reorder."""

from __future__ import annotations

import torch

from coda.delta_sync import bitmap
from coda.delta_sync.contribution import (
    ContributionTableBuilder,
    direct_regions,
)
from coda.delta_sync.plan import build_plan, count_local_changes
from coda.delta_sync.reorder import (
    PackedBitmapSink,
    plan_windows,
    reorder_windows,
)
from coda.delta_sync.tracker import DeltaBitmapTracker, ShardEntry
from coda.delta_sync.types import TensorEncoding


class _StepOptimizer(torch.optim.Optimizer):
    def __init__(self, params):
        super().__init__(params, {"lr": 0.0})
        self.updates: dict[int, torch.Tensor] = {}

    def step(self, closure=None):
        del closure
        with torch.no_grad():
            for group in self.param_groups:
                for param in group["params"]:
                    new_value = self.updates.pop(id(param), None)
                    if new_value is not None:
                        param.copy_(new_value)
        return None


def test_tracker_to_reorder_two_buckets_non_byte_shard_lengths():
    # Bucket 0 has two shards with lengths 5 and 4 (non-multiples of 8 and the
    # second crosses a byte boundary): bits [0,5) and [5,9).  Bucket 1 starts
    # at byte offset 16 and has a 6-bit shard.
    old_values = {
        "p0": torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32),
        "p1": torch.tensor([10.0, 11.0, 12.0, 13.0], dtype=torch.float32),
        "p2": torch.tensor([20.0, 21.0, 22.0, 23.0, 24.0, 25.0], dtype=torch.float32),
    }
    new_values = {
        "p0": torch.tensor([1.0, 99.0, 3.0, 4.0, 77.0], dtype=torch.float32),
        "p1": torch.tensor([10.0, 11.0, 55.0, 66.0], dtype=torch.float32),
        "p2": torch.tensor([88.0, 21.0, 22.0, 23.0, 24.0, 33.0], dtype=torch.float32),
    }
    p0 = torch.nn.Parameter(old_values["p0"].clone())
    p1 = torch.nn.Parameter(old_values["p1"].clone())
    p2 = torch.nn.Parameter(old_values["p2"].clone())
    optimizer = _StepOptimizer([p0, p1, p2])
    entries = [
        ShardEntry(
            shard_id=0,
            optimizer_shard=p0,
            gbuf_idx=0,
            bucket_id=0,
            gbuf_local_range=(0, 5),
            param_range=(100, 105),
            view_dtype=torch.int32,
        ),
        ShardEntry(
            shard_id=1,
            optimizer_shard=p1,
            gbuf_idx=0,
            bucket_id=0,
            gbuf_local_range=(5, 9),
            param_range=(105, 109),
            view_dtype=torch.int32,
        ),
        ShardEntry(
            shard_id=2,
            optimizer_shard=p2,
            gbuf_idx=0,
            bucket_id=1,
            gbuf_local_range=(0, 6),
            param_range=(0, 6),
            view_dtype=torch.int32,
        ),
    ]
    tracker = DeltaBitmapTracker(
        optimizer, entries, bucket_bit_lengths={(0, 0): 9, (0, 1): 6}
    ).attach()
    assert tracker.bucket_bit_offsets == {(0, 0): 0, (0, 1): 16}

    builder = ContributionTableBuilder()
    tid0 = builder.add_tensor("t0", (5,), torch.float32)
    tid1 = builder.add_tensor("t1", (4,), torch.float32)
    tid2 = builder.add_tensor("t2", (6,), torch.float32)
    builder.add_regions(
        tid0, direct_regions(0, tracker.rank_bit_offset((0, 0), 0), (5,))
    )
    builder.add_regions(
        tid1, direct_regions(0, tracker.rank_bit_offset((0, 0), 5), (4,))
    )
    builder.add_regions(
        tid2, direct_regions(0, tracker.rank_bit_offset((0, 1), 0), (6,))
    )
    # Restrict every region to its ShardEntry.gbuf_local_range mapped into
    # rank-local coordinates; this also rejects bucket padding/boundary spill.
    table = builder.build(
        local_bit_lengths={0: tracker.rank_bit_length},
        local_valid_ranges={0: tuple(tracker.shard_local_ranges.values())},
    )

    tracker.begin_step()
    optimizer.updates[id(p0)] = new_values["p0"]
    optimizer.updates[id(p1)] = new_values["p1"]
    optimizer.updates[id(p2)] = new_values["p2"]
    optimizer.step()
    tracker.end_step(True)
    assert not tracker.round_invalidated

    # Tracker rank bitmap matches the direct parameter bit comparison mapped
    # into rank-local coordinates.
    expected_rank_bits = torch.zeros(tracker.rank_bit_length, dtype=torch.bool)
    expected_by_tensor = {}
    for tid, name, param, local_base in [
        (tid0, "p0", p0, tracker.rank_bit_offset((0, 0), 0)),
        (tid1, "p1", p1, tracker.rank_bit_offset((0, 0), 5)),
        (tid2, "p2", p2, tracker.rank_bit_offset((0, 1), 0)),
    ]:
        old_bits = old_values[name].reshape(-1).view(torch.int32)
        new_bits = param.detach().reshape(-1).view(torch.int32)
        changed = old_bits != new_bits
        expected_by_tensor[tid] = changed
        expected_rank_bits[local_base : local_base + changed.numel()] = changed
    rank_bits = bitmap.unpack_bools(tracker.rank_bitmap, tracker.rank_bit_length)
    assert torch.equal(rank_bits, expected_rank_bits)

    counts = count_local_changes(table, 0, tracker.rank_bitmap)
    assert counts.tolist() == [
        int(expected_by_tensor[tid].sum()) for tid in (tid0, tid1, tid2)
    ]
    plan = build_plan(
        table,
        counts.tolist(),
        dense_fallback_byte_ratio=10.0,
    )
    for tid in (tid0, tid1, tid2):
        assert plan.encoding_for(tid) is TensorEncoding.DELTA

    # One-byte windows split the 9-bit bucket across window boundaries.
    windows = plan_windows(table, plan, window_bytes=1)
    sink = PackedBitmapSink(table)
    reorder_counts, stats = reorder_windows(
        table,
        windows,
        {0: tracker.rank_bitmap},
        sink=sink,
        tile_bits=3,
    )
    assert stats.windows >= 2
    for tid in (tid0, tid1, tid2):
        numel = table.tensor(tid).numel
        got = bitmap.unpack_bools(sink.packed_bitmap(tid), numel)
        expected = expected_by_tensor[tid]
        assert torch.equal(got, expected), f"tensor {tid}"
        assert reorder_counts[tid] == int(expected.sum())
        assert int(counts[tid].item()) == int(expected.sum())
