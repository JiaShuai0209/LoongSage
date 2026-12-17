"""Tests for optimizer bitmap tracking.

Fake optimizer mirrors the step-hook behavior of ``torch.optim.Optimizer``
(step pre/post hooks) and the ``param_groups`` swap performed by
``megatron.core.optimizer.cpu_offloading.chunked_optimizer_state_offload._step_subset``.
"""

from __future__ import annotations

import pytest
import torch

from coda.delta_sync import bitmap
from coda.delta_sync.tracker import DeltaBitmapTracker, ShardEntry


class _MutatingOptimizer(torch.optim.Optimizer):
    """Toy inner optimizer: copies registered tensors into params during step."""

    def __init__(self, params):
        super().__init__(params, {"lr": 0.0})
        self.updates: dict[int, torch.Tensor] = {}

    def step(self, closure=None):
        del closure
        for group in self.param_groups:
            for param in group["params"]:
                new_value = self.updates.pop(id(param), None)
                if new_value is not None:
                    with torch.no_grad():
                        param.copy_(new_value)
        return None


def _bf16(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.bfloat16)


def _entry(
    shard_id: int,
    param: torch.nn.Parameter,
    bucket_id: int,
    bucket_start: int,
    *,
    gbuf_idx: int = 0,
) -> ShardEntry:
    numel = param.numel()
    return ShardEntry(
        shard_id=shard_id,
        optimizer_shard=param,
        gbuf_idx=gbuf_idx,
        bucket_id=bucket_id,
        gbuf_local_range=(bucket_start, bucket_start + numel),
        param_range=(0, numel),
        view_dtype=torch.int16 if param.dtype == torch.bfloat16 else torch.int32,
    )


def _swapped_step(opt: _MutatingOptimizer, params) -> None:
    """Mirror ``_step_subset``: replace param_groups, step, restore."""
    original = opt.param_groups
    opt.param_groups = [{"params": list(params)}]
    try:
        opt.step()
    finally:
        opt.param_groups = original


def _bits(bitmap_tensor, bit_length):
    return bitmap.unpack_bools(bitmap_tensor, bit_length).tolist()


def test_plus_zero_and_minus_zero_compare_as_changed_bits():
    pos_zero = _bf16([0.0])
    neg_zero = _bf16([-0.0])
    assert pos_zero.view(torch.int16).tolist() != neg_zero.view(torch.int16).tolist()

    param = torch.nn.Parameter(pos_zero.clone())
    opt = _MutatingOptimizer([param])
    tracker = DeltaBitmapTracker(opt, [_entry(0, param, 0, 0)]).attach()

    tracker.begin_step()
    opt.updates[id(param)] = neg_zero
    opt.step()
    tracker.end_step(True)
    assert _bits(tracker.local_bitmap((0, 0)), 1) == [True]

    tracker.commit_round()
    assert _bits(tracker.local_bitmap((0, 0)), 1) == [False]


def test_nan_bit_patterns_compare_by_raw_bits():
    def _nan_from_bits(bits: int) -> torch.Tensor:
        raw = torch.tensor([bits], dtype=torch.int16)
        return raw.view(torch.bfloat16)

    same_payload = _nan_from_bits(0x7FC1)
    other_payload = _nan_from_bits(0x7FC2)
    assert torch.isnan(same_payload).all() and torch.isnan(other_payload).all()

    param = torch.nn.Parameter(same_payload.clone())
    opt = _MutatingOptimizer([param])
    tracker = DeltaBitmapTracker(opt, [_entry(0, param, 0, 0)]).attach()

    tracker.begin_step()
    opt.updates[id(param)] = same_payload.clone()
    opt.step()
    tracker.end_step(True)
    assert _bits(tracker.local_bitmap((0, 0)), 1) == [False]

    tracker.begin_step()
    opt.updates[id(param)] = other_payload.clone()
    opt.step()
    tracker.end_step(True)
    assert _bits(tracker.local_bitmap((0, 0)), 1) == [True]


def test_partial_update_sets_only_changed_elements():
    old = _bf16([1.0, 2.0, 3.0, 4.0, 5.0])
    new = _bf16([1.0, 2.0, 7.0, 4.0, 5.0])
    param = torch.nn.Parameter(old.clone())
    opt = _MutatingOptimizer([param])
    tracker = DeltaBitmapTracker(opt, [_entry(0, param, 0, 0)]).attach()

    tracker.begin_step()
    opt.updates[id(param)] = new
    opt.step()
    tracker.end_step(True)
    assert _bits(tracker.local_bitmap((0, 0)), 5) == [False, False, True, False, False]
    assert bitmap.tail_is_zero(tracker.local_bitmap((0, 0)), 5)


def test_fp32_param_uses_int32_view_dtype():
    old = torch.tensor([0.0, 1.5, -2.0], dtype=torch.float32)
    new = torch.tensor([0.0, 2.5, -2.0], dtype=torch.float32)
    param = torch.nn.Parameter(old.clone())
    opt = _MutatingOptimizer([param])
    tracker = DeltaBitmapTracker(opt, [_entry(0, param, 0, 0)]).attach()
    tracker.begin_step()
    opt.updates[id(param)] = new
    opt.step()
    tracker.end_step(True)
    assert _bits(tracker.local_bitmap((0, 0)), 3) == [False, True, False]


def test_dtype_and_view_dtype_mismatch_raise():
    param = torch.nn.Parameter(_bf16([1.0]))
    opt = _MutatingOptimizer([param])
    bad = ShardEntry(
        shard_id=0,
        optimizer_shard=param,
        gbuf_idx=0,
        bucket_id=0,
        gbuf_local_range=(0, 1),
        param_range=(0, 1),
        view_dtype=torch.int32,
    )
    with pytest.raises(ValueError, match="view_dtype"):
        DeltaBitmapTracker(opt, [bad])

    fp32_param = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
    bad_param_dtype = ShardEntry(
        shard_id=0,
        optimizer_shard=fp32_param,
        gbuf_idx=0,
        bucket_id=0,
        gbuf_local_range=(0, 2),
        param_range=(0, 2),
        view_dtype=torch.int16,
    )
    with pytest.raises(ValueError, match="view_dtype"):
        DeltaBitmapTracker(opt, [bad_param_dtype])

    int_param = torch.nn.Parameter(torch.zeros(2, dtype=torch.int64), requires_grad=False)
    with pytest.raises(ValueError, match="unsupported parameter dtype"):
        DeltaBitmapTracker(
            opt,
            [
                ShardEntry(
                    shard_id=0,
                    optimizer_shard=int_param,
                    gbuf_idx=0,
                    bucket_id=0,
                    gbuf_local_range=(0, 2),
                    param_range=(0, 2),
                    view_dtype=torch.int64,
                )
            ],
        )


def test_replacing_param_dtype_after_attach_is_rejected_in_hook():
    param = torch.nn.Parameter(_bf16([1.0]))
    opt = _MutatingOptimizer([param])
    tracker = DeltaBitmapTracker(opt, [_entry(0, param, 0, 0)]).attach()
    param.data = torch.ones(1, dtype=torch.float32)
    tracker.begin_step()
    with pytest.raises(ValueError, match="view_dtype"):
        opt.step()


def test_multiple_steps_or_accumulate_until_commit():
    old = _bf16([1.0, 2.0, 3.0, 4.0])
    param = torch.nn.Parameter(old.clone())
    opt = _MutatingOptimizer([param])
    tracker = DeltaBitmapTracker(opt, [_entry(0, param, 0, 0)]).attach()

    tracker.begin_step()
    step1 = _bf16([9.0, 2.0, 3.0, 4.0])
    opt.updates[id(param)] = step1
    opt.step()
    tracker.end_step(True)

    tracker.begin_step()
    # Revert index 0 and change index 3 in the same round: bit 0 stays set by OR.
    step2 = _bf16([1.0, 2.0, 3.0, 8.0])
    opt.updates[id(param)] = step2
    opt.step()
    tracker.end_step(True)
    assert _bits(tracker.local_bitmap((0, 0)), 4) == [True, False, False, True]

    tracker.commit_round()
    assert _bits(tracker.local_bitmap((0, 0)), 4) == [False, False, False, False]


def test_failed_step_keeps_bitmap_and_marks_round_invalidated():
    old = _bf16([1.0, 2.0])
    param = torch.nn.Parameter(old.clone())
    opt = _MutatingOptimizer([param])
    tracker = DeltaBitmapTracker(opt, [_entry(0, param, 0, 0)]).attach()

    tracker.begin_step()
    opt.updates[id(param)] = _bf16([5.0, 2.0])
    opt.step()
    tracker.end_step(False)
    assert tracker.round_invalidated
    assert _bits(tracker.local_bitmap((0, 0)), 2) == [True, False]

    # Bitmap persists until an explicit commit; mark_invalidated keeps it too.
    tracker.mark_invalidated()
    assert _bits(tracker.local_bitmap((0, 0)), 2) == [True, False]
    tracker.commit_round()
    assert not tracker.round_invalidated
    assert _bits(tracker.local_bitmap((0, 0)), 2) == [False, False]


def test_qat_step_marks_round_invalidated():
    param = torch.nn.Parameter(_bf16([1.0]))
    opt = _MutatingOptimizer([param])
    tracker = DeltaBitmapTracker(opt, [_entry(0, param, 0, 0)]).attach()
    tracker.begin_step()
    opt.step()
    tracker.end_step(True, has_qat=True)
    assert tracker.round_invalidated


def test_non_multiple_of_8_shard_lengths_and_offsets():
    # Bucket has 16 bits; entries occupy [0,4), [5,11), [12,15); gaps stay zero.
    p4 = torch.nn.Parameter(_bf16([1.0, 2.0, 3.0, 4.0]))
    p6 = torch.nn.Parameter(_bf16([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    p3 = torch.nn.Parameter(_bf16([1.0, 2.0, 3.0]))
    opt = _MutatingOptimizer([p4, p6, p3])
    entries = [
        _entry(0, p4, 0, 0),
        _entry(1, p6, 0, 5),
        _entry(2, p3, 0, 12),
    ]
    tracker = DeltaBitmapTracker(opt, entries, {(0, 0): 16}).attach()

    tracker.begin_step()
    opt.updates[id(p4)] = _bf16([1.0, 9.0, 3.0, 4.0])  # bit 1
    opt.updates[id(p6)] = _bf16([1.0, 2.0, 3.0, 9.0, 5.0, 9.0])  # bits 8,10
    opt.updates[id(p3)] = _bf16([9.0, 2.0, 9.0])  # bits 12,14
    opt.step()
    tracker.end_step(True)

    expected = [False] * 16
    expected[1] = True
    expected[8] = True
    expected[10] = True
    expected[12] = True
    expected[14] = True
    assert _bits(tracker.local_bitmap((0, 0)), 16) == expected
    assert bitmap.tail_is_zero(tracker.local_bitmap((0, 0)), 16)
    assert tracker.bucket_popcount((0, 0)) == 5


def test_shard_with_4_bit_length_roundtrips():
    p = torch.nn.Parameter(_bf16([0.0, 0.0, 0.0, 0.0]))
    opt = _MutatingOptimizer([p])
    tracker = DeltaBitmapTracker(opt, [_entry(0, p, 0, 0)], {(0, 0): 4}).attach()
    tracker.begin_step()
    opt.updates[id(p)] = _bf16([1.0, 0.0, 0.0, 1.0])
    opt.step()
    tracker.end_step(True)
    assert _bits(tracker.local_bitmap((0, 0)), 4) == [True, False, False, True]
    assert tracker.local_bitmap((0, 0)).numel() == 1
    assert int(tracker.local_bitmap((0, 0))[0]) == 0b1001


def test_shard_with_2_bit_length_roundtrips():
    p = torch.nn.Parameter(_bf16([0.0, 0.0]))
    opt = _MutatingOptimizer([p])
    tracker = DeltaBitmapTracker(opt, [_entry(0, p, 0, 0)], {(0, 0): 2}).attach()
    tracker.begin_step()
    opt.updates[id(p)] = _bf16([0.0, 1.0])
    opt.step()
    tracker.end_step(True)
    assert _bits(tracker.local_bitmap((0, 0)), 2) == [False, True]
    assert int(tracker.local_bitmap((0, 0))[0]) == 0b10
    assert bitmap.tail_is_zero(tracker.local_bitmap((0, 0)), 2)


def test_chunk_swap_and_bypass_paths_hit_hooks():
    p0 = torch.nn.Parameter(_bf16([1.0, 2.0]))
    p1 = torch.nn.Parameter(_bf16([3.0, 4.0]))
    opt = _MutatingOptimizer([p0, p1])
    tracker = DeltaBitmapTracker(
        opt,
        [_entry(0, p0, 0, 0), _entry(1, p1, 0, 2)],
        {(0, 0): 4},
    ).attach()

    tracker.begin_step()
    # Chunk offload swaps param_groups per chunk; hooks must still fire.
    opt.updates[id(p0)] = _bf16([1.0, 9.0])
    _swapped_step(opt, [p0])
    opt.updates[id(p1)] = _bf16([9.0, 4.0])
    _swapped_step(opt, [p1])
    tracker.end_step(True)
    assert _bits(tracker.local_bitmap((0, 0)), 4) == [False, True, True, False]

    tracker.commit_round()
    tracker.begin_step()
    # Empty subset step is a no-op for comparison; bypass path (no swap) hits hooks.
    _swapped_step(opt, [])
    opt.updates[id(p0)] = _bf16([8.0, 9.0])
    opt.step()
    tracker.end_step(True)
    assert _bits(tracker.local_bitmap((0, 0)), 4) == [True, False, False, False]


def test_missing_shard_coverage_marks_round_invalidated():
    p0 = torch.nn.Parameter(_bf16([1.0]))
    p1 = torch.nn.Parameter(_bf16([1.0]))
    opt = _MutatingOptimizer([p0, p1])
    tracker = DeltaBitmapTracker(
        opt, [_entry(0, p0, 0, 0), _entry(1, p1, 0, 1)], {(0, 0): 2}
    ).attach()
    tracker.begin_step()
    _swapped_step(opt, [p0])
    tracker.end_step(True)
    assert tracker.round_invalidated

    # Empty shard table ranks are never invalidated by coverage.
    empty_opt = _MutatingOptimizer([p0])
    empty_tracker = DeltaBitmapTracker(empty_opt, [], {}).attach()
    empty_tracker.begin_step()
    empty_opt.step()
    empty_tracker.end_step(True)
    assert not empty_tracker.round_invalidated


def test_budget_exceeded_marks_fallback_and_skips_bitmap():
    p = torch.nn.Parameter(_bf16([1.0, 2.0, 3.0, 4.0]))
    opt = _MutatingOptimizer([p])
    calls = []
    tracker = DeltaBitmapTracker(
        opt,
        [_entry(0, p, 0, 0)],
        snapshot_budget_bytes=4,  # 8 bytes needed
        on_budget_exceeded=calls.append,
    ).attach()
    tracker.begin_step()
    opt.updates[id(p)] = _bf16([9.0, 9.0, 9.0, 9.0])
    opt.step()
    tracker.end_step(True)
    assert tracker.fallback_shard_ids == {0}
    assert len(calls) == 1 and calls[0][0].shard_id == 0
    assert _bits(tracker.local_bitmap((0, 0)), 4) == [False, False, False, False]
    assert not tracker.round_invalidated
    tracker.commit_round()
    assert not tracker.fallback_shard_ids


def test_overlapping_bucket_ranges_and_bad_lengths_rejected():
    p0 = torch.nn.Parameter(_bf16([1.0, 2.0]))
    p1 = torch.nn.Parameter(_bf16([1.0, 2.0]))
    opt = _MutatingOptimizer([p0, p1])
    with pytest.raises(ValueError, match="overlapping"):
        DeltaBitmapTracker(
            opt, [_entry(0, p0, 0, 0), _entry(1, p1, 0, 1)], {(0, 0): 4}
        )
    bad_len = ShardEntry(
        shard_id=0,
        optimizer_shard=p0,
        gbuf_idx=0,
        bucket_id=0,
        gbuf_local_range=(0, 3),
        param_range=(0, 2),
        view_dtype=torch.int16,
    )
    with pytest.raises(ValueError, match="bit_length"):
        DeltaBitmapTracker(opt, [bad_len])

def test_non_contiguous_shard_ids_use_entry_positions():
    p_a = torch.nn.Parameter(_bf16([1.0, 2.0]))
    p_b = torch.nn.Parameter(_bf16([3.0, 4.0]))
    opt = _MutatingOptimizer([p_a, p_b])
    tracker = DeltaBitmapTracker(
        opt,
        [_entry(7, p_a, 0, 0), _entry(3, p_b, 0, 2)],
        {(0, 0): 4},
    ).attach()
    tracker.begin_step()
    opt.updates[id(p_b)] = _bf16([9.0, 4.0])
    opt.step()
    tracker.end_step(True)
    assert _bits(tracker.local_bitmap((0, 0)), 4) == [False, False, True, False]
    assert not tracker.round_invalidated


def test_shard_bit_length_must_equal_optimizer_shard_numel():
    param = torch.nn.Parameter(_bf16([1.0] * 8))
    opt = _MutatingOptimizer([param])
    bad = ShardEntry(
        shard_id=0,
        optimizer_shard=param,
        gbuf_idx=0,
        bucket_id=0,
        gbuf_local_range=(0, 4),
        param_range=(0, 8),
        view_dtype=torch.int16,
    )
    with pytest.raises(ValueError, match="bit_length"):
        DeltaBitmapTracker(opt, [bad])


def test_internal_buffers_follow_input_device(monkeypatch):
    param = torch.nn.Parameter(_bf16([1.0, 2.0, 3.0, 4.0]))
    opt = _MutatingOptimizer([param])
    created_devices = []
    original_empty = torch.empty
    original_zeros = torch.zeros

    def capture_empty(*args, **kwargs):
        created_devices.append(("empty", kwargs.get("device")))
        return original_empty(*args, **kwargs)

    def capture_zeros(*args, **kwargs):
        created_devices.append(("zeros", kwargs.get("device")))
        return original_zeros(*args, **kwargs)

    import coda.delta_sync.tracker as tracker_module
    import coda.delta_sync.bitmap as bitmap_module

    monkeypatch.setattr(tracker_module.torch, "empty", capture_empty)
    monkeypatch.setattr(bitmap_module.torch, "zeros", capture_zeros)
    tracker = DeltaBitmapTracker(opt, [_entry(0, param, 0, 0)], {(0, 0): 4}).attach()
    tracker.begin_step()
    opt.updates[id(param)] = _bf16([1.0, 9.0, 3.0, 4.0])
    opt.step()
    tracker.end_step(True)
    assert tracker.local_bitmap((0, 0)).device == param.device
    assert tracker._scratch is not None and tracker._scratch.device == param.device
    empty_calls = [d for kind, d in created_devices if kind == "empty"]
    assert empty_calls and all(d == param.device for d in empty_calls)
    zero_calls = [d for kind, d in created_devices if kind == "zeros"]
    assert zero_calls and all(d == param.device for d in zero_calls)


def test_comparison_tiles_across_tile_boundaries():
    old = _bf16([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    param = torch.nn.Parameter(old.clone())
    opt = _MutatingOptimizer([param])
    tracker = DeltaBitmapTracker(
        opt, [_entry(0, param, 0, 1)], {(0, 0): 9}, comparison_tile_bits=2
    ).attach()
    tracker.begin_step()
    new = _bf16([1.0, 2.0, 9.0, 4.0, 9.0, 6.0, 9.0])
    opt.updates[id(param)] = new
    opt.step()
    tracker.end_step(True)
    assert _bits(tracker.local_bitmap((0, 0)), 9) == [
        False,
        False,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
    ]

def test_single_rank_bitmap_offsets_views_and_bucket_conversion():
    p0 = torch.nn.Parameter(_bf16([1.0] * 5))  # bucket 0: bits [0, 5)
    p1 = torch.nn.Parameter(_bf16([2.0] * 4))  # bucket 0: bits [5, 9)
    p2 = torch.nn.Parameter(_bf16([3.0] * 6))  # bucket 1: bits [0, 6)
    opt = _MutatingOptimizer([p0, p1, p2])
    entries = [
        ShardEntry(0, p0, 0, 0, (0, 5), (10, 15), torch.int16),
        ShardEntry(1, p1, 0, 0, (5, 9), (15, 19), torch.int16),
        ShardEntry(2, p2, 0, 1, (0, 6), (0, 6), torch.int16),
    ]
    tracker = DeltaBitmapTracker(
        opt, entries, bucket_bit_lengths={(0, 0): 9, (0, 1): 6}
    ).attach()
    # Bucket 1 starts at the next byte boundary after bucket 0's 9 bits.
    assert tracker.bucket_bit_offsets == {(0, 0): 0, (0, 1): 16}
    assert tracker.bucket_local_ranges == {(0, 0): (0, 9), (0, 1): (16, 22)}
    assert tracker.valid_local_ranges == ((0, 9), (16, 22))
    assert tracker.shard_local_ranges == {0: (0, 5), 1: (5, 9), 2: (16, 22)}
    assert tracker.rank_bit_length == 22
    assert tracker.rank_bitmap.numel() == bitmap.packed_bytes(22) == 3
    assert tracker.rank_bit_offset((0, 0), 0) == 0
    assert tracker.rank_bit_offset((0, 0), 5) == 5
    assert tracker.rank_bit_offset((0, 1), 0) == 16
    assert tracker.rank_bit_offset((0, 1), 6) == 22
    with pytest.raises(ValueError):
        tracker.rank_bit_offset((0, 0), 10)
    with pytest.raises(ValueError):
        tracker.rank_bit_offset((0, 0), -1)
    with pytest.raises(KeyError):
        tracker.rank_bit_offset((9, 0), 0)

    # Per-bucket accessors are views into the one rank bitmap.
    view0 = tracker.local_bitmap((0, 0))
    view1 = tracker.local_bitmap((0, 1))
    assert view0.data_ptr() == tracker.rank_bitmap.data_ptr()
    assert view1.data_ptr() == tracker.rank_bitmap.data_ptr() + 2
    assert tracker.bucket_bitmaps[(0, 0)].data_ptr() == view0.data_ptr()
    assert tracker.bucket_bitmaps[(0, 1)].data_ptr() == view1.data_ptr()
    assert view0.numel() == bitmap.packed_bytes(9) == 2
    assert view1.numel() == bitmap.packed_bytes(6) == 1

    tracker.begin_step()
    # Change p0[1], p1[2], p1[3] (bits 7 and 8 cross the byte boundary),
    # and p2[0], p2[5] (bits 16 and 21 in the rank bitmap).
    opt.updates[id(p0)] = _bf16([1.0, 9.0, 1.0, 1.0, 1.0])
    opt.updates[id(p1)] = _bf16([2.0, 2.0, 9.0, 9.0])
    opt.updates[id(p2)] = _bf16([9.0, 3.0, 3.0, 3.0, 3.0, 9.0])
    opt.step()
    tracker.end_step(True)
    assert not tracker.round_invalidated
    rank_bits = bitmap.unpack_bools(tracker.rank_bitmap, 22)
    expected_rank_bits = torch.zeros(22, dtype=torch.bool)
    expected_rank_bits[[1, 7, 8, 16, 21]] = True
    assert torch.equal(rank_bits, expected_rank_bits)
    # Padding bits between buckets (9..15) and tail (22..23) stay zero.
    all_bits = bitmap.unpack_bools(tracker.rank_bitmap, 24)
    assert not bool(all_bits[9:16].any())
    assert not bool(all_bits[22:].any())
    assert _bits(view0, 9) == [
        False,
        True,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
    ]
    assert _bits(view1, 6) == [True, False, False, False, False, True]
    assert tracker.bucket_popcount((0, 0)) == 3
    assert tracker.bucket_popcount((0, 1)) == 2

    tracker.commit_round()
    assert not bool(tracker.rank_bitmap.any())
    assert not bool(tracker.local_bitmap((0, 0)).any())
    assert not bool(tracker.local_bitmap((0, 1)).any())


def test_param_range_tracks_full_megatron_param_interval():
    shard = torch.nn.Parameter(_bf16([1.0] * 4))
    opt = _MutatingOptimizer([shard])
    entry = ShardEntry(
        shard_id=0,
        optimizer_shard=shard,
        gbuf_idx=0,
        bucket_id=0,
        gbuf_local_range=(0, 4),
        param_range=(100, 104),
        view_dtype=torch.int16,
    )
    tracker = DeltaBitmapTracker(opt, [entry]).attach()
    assert tracker.entries[0].param_range == (100, 104)
    bad = ShardEntry(
        shard_id=0,
        optimizer_shard=shard,
        gbuf_idx=0,
        bucket_id=0,
        gbuf_local_range=(0, 4),
        param_range=(100, 103),
        view_dtype=torch.int16,
    )
    with pytest.raises(ValueError, match="param_range"):
        DeltaBitmapTracker(opt, [bad])
    bad_negative = ShardEntry(
        shard_id=0,
        optimizer_shard=shard,
        gbuf_idx=0,
        bucket_id=0,
        gbuf_local_range=(0, 4),
        param_range=(-1, 3),
        view_dtype=torch.int16,
    )
    with pytest.raises(ValueError, match="param_range"):
        DeltaBitmapTracker(opt, [bad_negative])

def test_different_gbuf_idx_same_bucket_id_do_not_conflict():
    p0 = torch.nn.Parameter(_bf16([1.0, 2.0, 3.0, 4.0, 5.0]))
    p1 = torch.nn.Parameter(_bf16([6.0, 7.0, 8.0, 9.0, 10.0]))
    opt = _MutatingOptimizer([p0, p1])
    entries = [
        ShardEntry(0, p0, 0, 0, (0, 5), (0, 5), torch.int16),
        ShardEntry(1, p1, 1, 0, (0, 5), (5, 10), torch.int16),
    ]
    tracker = DeltaBitmapTracker(
        opt, entries, bucket_bit_lengths={(0, 0): 5, (1, 0): 5}
    ).attach()
    assert tracker.bucket_bit_offsets == {(0, 0): 0, (1, 0): 8}
    assert tracker.rank_bit_length == 13
    assert tracker.bucket_bitmaps[(0, 0)].numel() == 1
    assert tracker.bucket_bitmaps[(1, 0)].numel() == 1
    assert tracker.bucket_bitmaps[(1, 0)].data_ptr() == tracker.rank_bitmap.data_ptr() + 1
    tracker.begin_step()
    opt.updates[id(p0)] = _bf16([9.0, 2.0, 3.0, 4.0, 5.0])
    opt.updates[id(p1)] = _bf16([6.0, 7.0, 8.0, 9.0, 99.0])
    opt.step()
    tracker.end_step(True)
    bits = bitmap.unpack_bools(tracker.rank_bitmap, tracker.rank_bit_length)
    expected = torch.zeros(tracker.rank_bit_length, dtype=torch.bool)
    expected[[0, 12]] = True
    assert torch.equal(bits, expected)
    assert tracker.bucket_popcount((0, 0)) == 1
    assert tracker.bucket_popcount((1, 0)) == 1
