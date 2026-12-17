"""Commit-barrier tests for DeltaBitmapTracker (C2)."""

from __future__ import annotations

import torch

from coda.delta_sync.tracker import DeltaBitmapTracker, ShardEntry


class _Optimizer(torch.optim.Optimizer):
    def __init__(self, params):
        super().__init__(params, {"lr": 0.0})
        self.updates: dict[int, torch.Tensor] = {}

    def step(self, closure=None):
        with torch.no_grad():
            for group in self.param_groups:
                for param in group["params"]:
                    delta = self.updates.pop(id(param), None)
                    if delta is not None:
                        param.add_(delta)
        return None


def _make_tracker(numel=4):
    param = torch.nn.Parameter(torch.zeros(numel, dtype=torch.float32))
    optimizer = _Optimizer([param])
    tracker = DeltaBitmapTracker(
        optimizer,
        [
            ShardEntry(
                shard_id=0,
                optimizer_shard=param,
                gbuf_idx=0,
                bucket_id=0,
                gbuf_local_range=(0, numel),
                param_range=(0, numel),
                view_dtype=torch.int32,
            )
        ],
        bucket_bit_lengths={(0, 0): numel},
    ).attach()
    return optimizer, tracker, param


def _change(optimizer, param, index=0):
    optimizer.updates[id(param)] = torch.tensor(
        [1.0 if i == index else 0.0 for i in range(param.numel())],
        dtype=torch.float32,
    )
    optimizer._optimizer = optimizer
    tracker = getattr(optimizer, "_tracker", None)
    raise AssertionError


def _step_change(tracker, optimizer, param, index=0):
    optimizer.updates[id(param)] = torch.tensor(
        [1.0 if i == index else 0.0 for i in range(param.numel())],
        dtype=torch.float32,
    )
    tracker.begin_step()
    optimizer.step()
    tracker.end_step(True)


def test_stale_or_duplicate_commit_never_clears_current_or_next_round():
    optimizer, tracker, param = _make_tracker(numel=8)
    _step_change(tracker, optimizer, param, 1)
    assert tracker.bucket_popcount((0, 0)) == 1
    assert tracker.consume_hook_seconds() >= 0.0
    assert tracker.consume_hook_seconds() == 0.0

    tracker.prepare_round(2, 5)
    # wrong target/attempt does not clear and keeps pending identity
    assert tracker.commit_round(1, 4) is False
    assert tracker.bucket_popcount((0, 0)) == 1
    assert tracker.pending_commit == (2, 5)

    assert tracker.commit_round(2, 5) is True
    assert tracker.bucket_popcount((0, 0)) == 0
    assert tracker.pending_commit is None

    # next round accumulates changes, then stale / duplicate commits arrive
    _step_change(tracker, optimizer, param, 3)
    assert tracker.bucket_popcount((0, 0)) == 1
    tracker.prepare_round(3, 7)
    _step_change(tracker, optimizer, param, 4)
    assert tracker.bucket_popcount((0, 0)) == 2
    assert tracker.commit_round(2, 5) is False  # duplicate old commit
    assert tracker.commit_round(3, 6) is False  # not the newest attempt
    # production tracker was bound: no-arg legacy commit must not clear either
    assert tracker.commit_round() is False
    assert tracker.bucket_popcount((0, 0)) == 2
    assert tracker.commit_round(3, 7) is True
    assert tracker.bucket_popcount((0, 0)) == 0


def test_failed_round_keeps_bitmap_clears_pending_and_forces_full():
    optimizer, tracker, param = _make_tracker(numel=8)
    _step_change(tracker, optimizer, param, 0)
    tracker.prepare_round(2, 5)
    tracker.mark_invalidated()
    assert tracker.round_invalidated is True
    assert tracker.pending_commit is None
    assert tracker.bucket_popcount((0, 0)) == 1
    # stale commit for the failed round is rejected
    assert tracker.commit_round(2, 5) is False
    assert tracker.bucket_popcount((0, 0)) == 1

    tracker.prepare_round(2, 6)
    assert tracker.commit_round(2, 5) is False
    assert tracker.bucket_popcount((0, 0)) == 1
    assert tracker.commit_round(2, 6) is True
    assert tracker.bucket_popcount((0, 0)) == 0
    assert tracker.round_invalidated is False
