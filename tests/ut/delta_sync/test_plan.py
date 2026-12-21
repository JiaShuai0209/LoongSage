"""Tests for plan finalization, collective reduction and Pass 2 verification.

Collective test mirrors the single ``all_reduce(SUM)`` over ``int64[2L+1]``
performed by every training rank after optimizer steps.
"""

from __future__ import annotations

import multiprocessing as mp
import socket

import pytest
import torch
import torch.distributed as dist

from coda.delta_sync.contribution import (
    ContributionTableBuilder,
    direct_regions,
    replicated_regions,
)
from coda.delta_sync.plan import (
    DependencyGroup,
    PlanMismatchError,
    all_reduce_decision_inputs,
    build_plan,
    count_local_changes,
    verify_pass2_changed_counts,
)
from coda.delta_sync.types import FullSendReason, TensorEncoding


def _table_with_tensors(entries):
    """entries: list of (name, shape, dtype, full_send_reason, group_ids)."""
    builder = ContributionTableBuilder()
    for index, (name, shape, dtype, reason, groups) in enumerate(entries):
        tid = builder.add_tensor(
            name, shape, dtype, full_send_reason=reason, group_ids=groups
        )
        if reason is None:
            builder.add_regions(tid, direct_regions(0, local_bit_offset=0, hf_shape=shape))
    return builder.build()


def _simple_table():
    return _table_with_tensors(
        [
            ("a", (16,), torch.bfloat16, None, ()),
            ("b", (4,), torch.float32, None, ()),
            ("c", (8,), torch.bfloat16, FullSendReason.PERSISTENT_BUFFER, ()),
        ]
    )


def test_threshold_exact_boundary_and_one_bit_over():
    table = _table_with_tensors(
        [
            ("bf16_ratio_1", (16,), torch.bfloat16, None, ()),
            ("bf16_ratio_half", (16,), torch.bfloat16, None, ()),
        ]
    )
    # bf16 N=16: bitmap = 2 B, full = 32 B, delta = 2 + 2k.
    # ratio=1.0: k=15 -> 32 == 32 -> DELTA; k=16 -> 34 > 32 -> FULL.
    ratio_one_plan = build_plan(
        table,
        global_counts=[15, 8],
        dense_fallback_byte_ratio=1.0,
    )
    assert ratio_one_plan.encoding_for(0) is TensorEncoding.DELTA
    assert ratio_one_plan.encoding_for(1) is TensorEncoding.DELTA

    over_plan = build_plan(
        table,
        global_counts=[16, 8],
        dense_fallback_byte_ratio=1.0,
    )
    assert over_plan.encoding_for(0) is TensorEncoding.FULL
    assert over_plan.reason_for(0) is FullSendReason.DENSE_FALLBACK
    assert over_plan.encoding_for(1) is TensorEncoding.DELTA

    # ratio=0.5: full threshold 16 B; 2 + 2k == 16 at k=7 -> DELTA; k=8 -> 18 > 16 -> FULL.
    half_table = _table_with_tensors([("bf16", (16,), torch.bfloat16, None, ())])
    at_boundary = build_plan(
        half_table, global_counts=[7], dense_fallback_byte_ratio=0.5
    )
    assert at_boundary.encoding_for(0) is TensorEncoding.DELTA
    just_over = build_plan(
        half_table, global_counts=[8], dense_fallback_byte_ratio=0.5
    )
    assert just_over.encoding_for(0) is TensorEncoding.FULL


def test_fp32_threshold_uses_four_byte_elements():
    table = _table_with_tensors([("fp32", (8,), torch.float32, None, ())])
    # N=8: bitmap=1 B, full=32 B, delta=1+4k.
    # ratio=1.0: k=7 -> 29 <= 32 DELTA; k=8 -> 33 > 32 FULL.
    assert (
        build_plan(table, [7], dense_fallback_byte_ratio=1.0).encoding_for(0)
        is TensorEncoding.DELTA
    )
    assert (
        build_plan(table, [8], dense_fallback_byte_ratio=1.0).encoding_for(0)
        is TensorEncoding.FULL
    )
    # ratio=0.5: threshold 16; k=3 -> 13 DELTA; k=4 -> 17 FULL.
    assert (
        build_plan(table, [3], dense_fallback_byte_ratio=0.5).encoding_for(0)
        is TensorEncoding.DELTA
    )
    assert (
        build_plan(table, [4], dense_fallback_byte_ratio=0.5).encoding_for(0)
        is TensorEncoding.FULL
    )


def test_zero_changes_skip_and_static_full_reasons():
    table = _simple_table()
    plan = build_plan(table, global_counts=[0, 1, 0], dense_fallback_byte_ratio=0.8)
    assert plan.encoding_for(0) is TensorEncoding.SKIP
    assert plan.reason_for(0) is None
    assert plan.encoding_for(1) is TensorEncoding.DELTA
    assert plan.encoding_for(2) is TensorEncoding.FULL
    assert plan.reason_for(2) is FullSendReason.PERSISTENT_BUFFER
    assert plan.skip_ids() == (0,)
    assert plan.delta_ids() == (1,)
    assert plan.full_ids() == (2,)


def test_global_full_flag_forces_full_with_reason():
    table = _simple_table()
    plan = build_plan(
        table,
        global_counts=[0, 2, 0],
        global_full_flags=[True, False, False],
        extra_full_reasons={0: FullSendReason.OVER_BUDGET},
    )
    assert plan.encoding_for(0) is TensorEncoding.FULL
    assert plan.reason_for(0) is FullSendReason.OVER_BUDGET
    assert plan.encoding_for(1) is TensorEncoding.DELTA


def test_dependency_group_closure_is_fixed_point_and_skips_when_all_unchanged():
    table = _table_with_tensors(
        [
            ("a", (4,), torch.bfloat16, None, ("g1",)),
            ("b", (4,), torch.bfloat16, None, ("g1", "g2")),
            ("c", (4,), torch.bfloat16, None, ("g2",)),
            ("d", (4,), torch.bfloat16, None, ()),
        ]
    )
    plan = build_plan(
        table,
        global_counts=[1, 0, 0, 2],
        dense_fallback_byte_ratio=0.8,
    )
    assert plan.encoding_for(0) is TensorEncoding.FULL
    assert plan.encoding_for(1) is TensorEncoding.FULL
    assert plan.encoding_for(2) is TensorEncoding.FULL
    assert plan.reason_for(0) is FullSendReason.GROUP_MEMBER_CHANGED
    assert plan.reason_for(1) is FullSendReason.GROUP_MEMBER_CHANGED
    assert plan.reason_for(2) is FullSendReason.GROUP_MEMBER_CHANGED
    assert plan.encoding_for(3) is TensorEncoding.DELTA

    unchanged = build_plan(
        table, global_counts=[0, 0, 0, 0], dense_fallback_byte_ratio=0.8
    )
    assert unchanged.encodings == (TensorEncoding.SKIP,) * 4


def test_explicit_dependency_group_closure_and_explicit_reload_false():
    table = _table_with_tensors(
        [
            ("a", (4,), torch.bfloat16, None, ()),
            ("b", (4,), torch.bfloat16, None, ()),
        ]
    )
    groups = [DependencyGroup(member_ids=(0, 1), reload_full=True, group_id="pair")]
    plan = build_plan(
        table,
        global_counts=[0, 1],
        dense_fallback_byte_ratio=0.8,
        groups=groups,
    )
    assert plan.encodings == (TensorEncoding.FULL, TensorEncoding.FULL)

    no_reload = [DependencyGroup(member_ids=(0, 1), reload_full=False, group_id="pair")]
    plan2 = build_plan(
        table,
        global_counts=[0, 1],
        dense_fallback_byte_ratio=0.8,
        groups=no_reload,
    )
    assert plan2.encodings == (TensorEncoding.SKIP, TensorEncoding.DELTA)


def test_round_invalidated_forces_every_tensor_full():
    table = _simple_table()
    plan = build_plan(
        table,
        global_counts=[0, 0, 0],
        round_invalidated=True,
        table_epoch=7,
        attempt_id=3,
        base_version=11,
    )
    assert plan.round_invalidated
    assert plan.encodings == (TensorEncoding.FULL,) * 3
    assert plan.reasons == (FullSendReason.ROUND_INVALIDATED,) * 3
    assert (plan.table_epoch, plan.attempt_id, plan.base_version) == (7, 3, 11)
    # Deterministic serialization reflects metadata.
    assert plan.to_bytes() == build_plan(
        table,
        global_counts=[0, 0, 0],
        round_invalidated=True,
        table_epoch=7,
        attempt_id=3,
        base_version=11,
    ).to_bytes()


def test_plan_bytes_deterministic_and_encoding_bytes():
    table = _simple_table()
    p1 = build_plan(table, [0, 2, 0], dense_fallback_byte_ratio=0.8)
    p2 = build_plan(table, [0, 2, 0], dense_fallback_byte_ratio=0.8)
    assert p1.to_bytes() == p2.to_bytes()
    assert p1.encodings_bytes() == bytes([0, 1, 2])


def test_pass2_verification_accepts_matching_and_rejects_mismatch():
    table = _simple_table()
    plan = build_plan(table, [0, 2, 0], dense_fallback_byte_ratio=0.8)
    verify_pass2_changed_counts(table, plan, {1: 2})
    verify_pass2_changed_counts(table, plan, {0: 0, 1: 2, 2: 0})

    with pytest.raises(PlanMismatchError, match="popcount"):
        verify_pass2_changed_counts(table, plan, {1: 3})
    with pytest.raises(PlanMismatchError, match="SKIP"):
        verify_pass2_changed_counts(table, plan, {0: 1, 1: 2})
    with pytest.raises(PlanMismatchError, match="no popcount"):
        verify_pass2_changed_counts(table, plan, {0: 0})
    with pytest.raises(PlanMismatchError, match="unknown"):
        verify_pass2_changed_counts(table, plan, {1: 2, 99: 0})

    # FULL tensor popcount is checked when Pass 2 provides it.
    full_plan = build_plan(table, [0, 18, 0], dense_fallback_byte_ratio=0.0)
    # ratio 0 forces any changed tensor full.
    assert full_plan.encoding_for(1) is TensorEncoding.FULL
    verify_pass2_changed_counts(table, full_plan, {1: 18})
    with pytest.raises(PlanMismatchError, match="popcount"):
        verify_pass2_changed_counts(table, full_plan, {1: 17})


def test_count_local_changes_counts_only_this_rank_blocks():
    table = _table_with_tensors([("w", (8,), torch.bfloat16, None, ())])
    # local bitmap bits 0..7
    bitmap = torch.tensor([0b10110010], dtype=torch.uint8)
    counts = count_local_changes(table, 0, bitmap)
    assert counts.tolist() == [4]
    other_rank = count_local_changes(table, 1, bitmap)
    assert other_rank.tolist() == [0]


def test_replicated_rank_contributes_zero_to_local_counts():
    from coda.delta_sync.contribution import ParallelCoords, ReplicatedOwner

    builder = ContributionTableBuilder()
    tid = builder.add_tensor("r", (4,), torch.bfloat16)
    owner = ReplicatedOwner(tp_rank=0, pp_rank=0)
    for rank in range(2):
        coords = ParallelCoords(tp_rank=0, pp_rank=0, dp_cp_rank=0, dp_cp_size=1)
        # rank 1 is modeled as a non-canonical TP copy (tp_rank=1).
        if rank == 1:
            coords = ParallelCoords(tp_rank=1, pp_rank=0, dp_cp_rank=0, dp_cp_size=1)
        builder.add_regions(
            tid, replicated_regions(rank, 0, 4, coords=coords, owner=owner)
        )
    table = builder.build()
    bitmap = torch.tensor([0b1111], dtype=torch.uint8)
    assert count_local_changes(table, 0, bitmap).tolist() == [4]
    assert count_local_changes(table, 1, bitmap).tolist() == [0]


# ---------------------------------------------------------------------------
# Multi-process Gloo reduction
# ---------------------------------------------------------------------------
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _all_reduce_worker(rank, world_size, port, local_counts, full_flag, invalid, queue):
    try:
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=world_size,
        )
        table = _simple_table()
        inputs = all_reduce_decision_inputs(
            table,
            torch.tensor(local_counts, dtype=torch.int64),
            torch.tensor(full_flag, dtype=torch.int64),
            invalid,
        )
        plan = build_plan(
            table,
            inputs.changed_counts,
            inputs.full_flags,
            round_invalidated=inputs.round_invalidated,
            dense_fallback_byte_ratio=0.8,
            table_epoch=2,
            attempt_id=5,
            base_version=9,
        )
        queue.put(
            {
                "rank": rank,
                "counts": list(inputs.changed_counts),
                "flags": list(inputs.full_flags),
                "invalid": inputs.round_invalidated,
                "bytes": plan.to_bytes(),
                "encodings": [int(e.value) for e in plan.encodings],

            }
        )
        dist.destroy_process_group()
    except Exception as exc:  # pragma: no cover - surfaced in parent
        import traceback

        queue.put({"rank": rank, "error": str(exc), "traceback": traceback.format_exc()})


def test_all_reduce_plans_are_byte_identical_across_ranks():
    world_size = 3
    port = _free_port()
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    per_rank = [
        ([3, 1, 0], [0, 0, 0], False),
        ([2, 1, 0], [0, 0, 0], False),
        ([0, 0, 0], [0, 1, 0], False),
    ]
    procs = [
        ctx.Process(
            target=_all_reduce_worker,
            args=(rank, world_size, port, *per_rank[rank], queue),
        )
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    results = {}
    for _ in range(world_size):
        item = queue.get(timeout=60)
        if "error" in item:
            pytest.fail(f"rank {item['rank']} failed: {item['error']}\n{item.get('traceback')}")
        results[item["rank"]] = item
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0
    assert set(results) == {0, 1, 2}
    assert all(result["bytes"] == results[0]["bytes"] for result in results.values())
    assert results[0]["counts"] == [5, 2, 0]
    assert results[0]["flags"] == [False, True, False]
    assert results[0]["invalid"] is False
    # Tensor 0: k=5 N=16 bf16 ratio 0.8 -> delta = 2 + 10 = 12 vs 0.8*32=25.6 -> DELTA
    # Tensor 1: forced FULL by flag; Tensor 2: static FULL.
    assert results[0]["encodings"] == [
        TensorEncoding.DELTA.value,
        TensorEncoding.FULL.value,
        TensorEncoding.FULL.value,
    ]


def test_all_reduce_propagates_round_invalidated_flag():
    world_size = 2
    port = _free_port()
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    per_rank = [
        ([0, 0, 0], [0, 0, 0], False),
        ([0, 0, 0], [0, 0, 0], True),
    ]
    procs = [
        ctx.Process(
            target=_all_reduce_worker,
            args=(rank, world_size, port, *per_rank[rank], queue),
        )
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    results = [_safe_queue_get(queue) for _ in range(world_size)]
    for proc in procs:
        proc.join(timeout=30)
    assert all("error" not in r for r in results)
    assert all(r["invalid"] is True for r in results)
    assert results[0]["bytes"] == results[1]["bytes"]
    assert results[0]["encodings"] == [TensorEncoding.FULL.value] * 3


def _safe_queue_get(queue):
    import queue as queue_module

    try:
        return queue.get(timeout=60)
    except queue_module.Empty:
        pytest.fail("worker did not return a result")

def test_count_local_changes_is_vectorized_over_multiple_intervals():
    from coda.delta_sync.contribution import (
        BitRegion,
        ContributionTableBuilder,
        direct_regions,
        restrict_regions_to_local_range,
    )

    builder = ContributionTableBuilder()
    tid_a = builder.add_tensor("a", (8,), torch.bfloat16)
    builder.add_regions(tid_a, direct_regions(0, 2, (8,)))
    tid_b = builder.add_tensor("b", (4,), torch.bfloat16)
    builder.add_regions(tid_b, direct_regions(0, 10, (4,)))
    table = builder.build()
    raw = torch.tensor([0b10110010, 0b00001001], dtype=torch.uint8)
    counts = count_local_changes(table, 0, raw)
    assert counts.tolist() == [4, 1]
    assert counts.dtype == torch.int64


def test_all_reduce_vector_follows_callers_device(monkeypatch):
    table = _simple_table()
    import coda.delta_sync.plan as plan_module

    seen = []
    original_zeros = plan_module.torch.zeros

    def capture_zeros(*args, **kwargs):
        seen.append(kwargs.get("device"))
        return original_zeros(*args, **kwargs)

    monkeypatch.setattr(plan_module.torch, "zeros", capture_zeros)
    device = torch.device("cpu")
    result = all_reduce_decision_inputs(
        table,
        torch.tensor([1, 0, 0], dtype=torch.int64),
        torch.tensor([0, 0, 0], dtype=torch.int64),
        False,
        device=device,
    )
    assert seen and seen[0] == device
    assert result.changed_counts == (1, 0, 0)


def test_default_flag_reason_is_neutral_rank_flagged():
    table = _simple_table()
    plan = build_plan(table, global_counts=[0, 1, 0], global_full_flags=[False, True, False])
    assert plan.reason_for(1) is FullSendReason.RANK_FLAGGED


def test_delta_index_encoding_threshold_and_disable_switch():
    from coda.delta_sync.plan import choose_delta_encoding

    # N=1024 bf16: bitmap=128 B. index width 4: k=31 -> 124 < 128 -> index; k=32 -> 128 == -> bitmap.
    assert choose_delta_encoding(1024, 31) is TensorEncoding.DELTA_INDEX
    assert choose_delta_encoding(1024, 32) is TensorEncoding.DELTA
    assert choose_delta_encoding(1024, 31, index_encoding=False) is TensorEncoding.DELTA
    # numel > 2^31-1 uses 8-byte indices.
    # bitmap = 2^31/8 = 2^28 bytes; 8-byte indices: k=2^25-1 fits, k=2^25 ties.
    assert choose_delta_encoding(2**31, 2**25 - 1) is TensorEncoding.DELTA_INDEX
    assert choose_delta_encoding(2**31, 2**25) is TensorEncoding.DELTA

    table = _table_with_tensors([("big", (1024,), torch.bfloat16, None, ())])
    plan = build_plan(table, [31], dense_fallback_byte_ratio=10.0)
    assert plan.encoding_for(0) is TensorEncoding.DELTA_INDEX
    assert plan.delta_ids() == (0,)
    plan_off = build_plan(
        table, [31], dense_fallback_byte_ratio=10.0, index_encoding=False
    )
    assert plan_off.encoding_for(0) is TensorEncoding.DELTA
    # Dense fallback uses the chosen (index) mask bytes.
    # N=1024 bf16 full=2048 B, ratio=0.1 -> threshold 204.8; k=100 index mask=400 +200=600 > 204.8.
    fb = build_plan(table, [100], dense_fallback_byte_ratio=0.1)
    assert fb.encoding_for(0) is TensorEncoding.FULL
    # round_invalidated still makes everything FULL.
    inv = build_plan(table, [1], round_invalidated=True)
    assert inv.encoding_for(0) is TensorEncoding.FULL
