"""Scale tests for table build, vectorized counting and lazy window planning.

Shapes follow the pinned DSV4.1-Flash layout: 40 layers, MoE expert FC1/FC2
shapes ``[2*2304, 5120]`` / ``[5120, 2304]``, hidden 5120, and real DP/TP
sub-slices produced with ``restrict_regions_to_local_range``.  The tensor
count matches a rank's slice of the full model (L >= 2,000) while keeping
test memory bounded.
"""

from __future__ import annotations

import time
import weakref
from dataclasses import replace

import torch

from coda.delta_sync import bitmap
from coda.delta_sync.contribution import (
    ContributionTableBuilder,
    restrict_regions_to_local_range,
    sharded_regions,
)
from coda.delta_sync.plan import build_plan, count_local_changes
from coda.delta_sync.reorder import WindowPlan, plan_windows
from coda.delta_sync.types import TensorEncoding

HIDDEN = 5120
INTERMEDIATE = 2304
TP = 2
DP = 4
RANKS = TP * DP
WINDOW_BYTES = 64 * 1024 * 1024


def _add_dp_sharded_tensor(
    builder: ContributionTableBuilder,
    cursors: list[int],
    name: str,
    shape: tuple[int, ...],
    shard_dim: int,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    tensor_id = builder.add_tensor(name, shape, dtype)
    for tp_rank in range(TP):
        full = sharded_regions(
            rank=0,
            local_bit_offset=0,
            hf_shape=shape,
            shard_dim=shard_dim,
            tp_rank=tp_rank,
            tp_size=TP,
        )
        local_numel = full[0].bit_length
        if local_numel % DP != 0:
            raise AssertionError("synthetic DP split must be aligned")
        for dp_rank in range(DP):
            rank = tp_rank * DP + dp_rank
            start = local_numel * dp_rank // DP
            end = local_numel * (dp_rank + 1) // DP
            sliced = restrict_regions_to_local_range(
                full, start, end, new_local_base=cursors[rank]
            )
            builder.add_regions(
                tensor_id, tuple(replace(region, rank=rank) for region in sliced)
            )
            cursors[rank] += end - start


def _build_realistic_table(
    *,
    layers: int = 40,
    experts: int = 48,
    full_expert_shapes: bool = True,
) -> tuple:
    cursors = [0] * RANKS
    builder = ContributionTableBuilder()
    head_count = 64
    group_count = 8
    head_size = 128
    for layer in range(layers):
        attention_shapes = [
            ("q", (head_count * head_size, HIDDEN), 0),
            ("k", (group_count * head_size, HIDDEN), 0),
            ("v", (group_count * head_size, HIDDEN), 0),
            ("o", (HIDDEN, HIDDEN), 1),
            ("norm", (HIDDEN,), 0),
        ]
        for suffix, shape, shard_dim in attention_shapes:
            if not full_expert_shapes and suffix in ("q", "k", "v", "o"):
                shape = (shape[0], 64) if len(shape) == 2 else shape
            _add_dp_sharded_tensor(
                builder,
                cursors,
                f"layers.{layer}.attn.{suffix}",
                shape,
                shard_dim,
            )
        for expert in range(experts):
            fc1_shape = (2 * INTERMEDIATE, HIDDEN)
            fc2_shape = (HIDDEN, INTERMEDIATE)
            if not full_expert_shapes:
                fc1_shape = (2 * INTERMEDIATE, 8)
                fc2_shape = (HIDDEN, 2)
            _add_dp_sharded_tensor(
                builder,
                cursors,
                f"layers.{layer}.experts.{expert}.fc1.weight",
                fc1_shape,
                0,
            )
            _add_dp_sharded_tensor(
                builder,
                cursors,
                f"layers.{layer}.experts.{expert}.fc2.weight",
                fc2_shape,
                1,
            )
    if not full_expert_shapes:
        _add_dp_sharded_tensor(
            builder, cursors, "shared.fc1.weight",
            (2 * INTERMEDIATE, HIDDEN), 0,
        )
        _add_dp_sharded_tensor(
            builder, cursors, "shared.fc2.weight",
            (HIDDEN, INTERMEDIATE), 1,
        )
    return builder, cursors


def test_scale_table_build_and_lazy_window_planning():
    start = time.perf_counter()
    builder, _cursors = _build_realistic_table(layers=40, experts=48)
    table = builder.build()
    build_seconds = time.perf_counter() - start
    tensor_count = table.tensor_count
    assert tensor_count >= 2000
    regions = table.regions
    retained_regions = sum(len(region_list) for region_list in regions)
    # Each tensor has TP x DP <= 8 boxes regardless of its row count.
    assert retained_regions <= 8 * tensor_count
    assert build_seconds < 10.0, f"table build took {build_seconds:.3f}s"

    plan_start = time.perf_counter()
    plan = build_plan(
        table,
        [1] * tensor_count,
        dense_fallback_byte_ratio=10.0,
    )
    assert plan.encoding_for(0) in (TensorEncoding.DELTA, TensorEncoding.DELTA_INDEX)
    plan_seconds = time.perf_counter() - plan_start
    assert plan_seconds < 2.0

    # Constructing the plan must not enumerate any window or box.
    ctor_start = time.perf_counter()
    window_plan = plan_windows(table, plan, window_bytes=WINDOW_BYTES)
    ctor_seconds = time.perf_counter() - ctor_start
    assert isinstance(window_plan, WindowPlan)
    assert ctor_seconds < 0.5
    assert set(vars(window_plan)) <= {"table", "plan", "window_bytes"}

    iterator = iter(window_plan)
    first_start = time.perf_counter()
    first = next(iterator)
    first_seconds = time.perf_counter() - first_start
    assert first_seconds < 2.0, f"first window planning took {first_seconds:.3f}s"
    assert 0 < first.payload_bytes() <= WINDOW_BYTES
    # A full window spans ~22 FC tensors and produces a few hundred boxes, not
    # one box per row (which would be >100k boxes per tensor set).
    assert len(first.blocks) <= 1000

    total_blocks = len(first.blocks)
    windows_seen = 1
    for window in iterator:
        windows_seen += 1
        total_blocks += len(window.blocks)
        assert 0 < window.payload_bytes() <= WINDOW_BYTES
        if windows_seen >= 8:
            break
    assert windows_seen == 8
    assert total_blocks <= 8000, f"{total_blocks} WindowBox objects for 8 windows"


def test_scale_vectorized_local_change_counts():
    builder, cursors = _build_realistic_table(
        layers=40, experts=48, full_expert_shapes=False
    )
    table = builder.build(
        local_bit_lengths={rank: cursors[rank] for rank in range(RANKS)}
    )
    assert table.tensor_count >= 2000
    # Rows >= 5000 are represented by the 5120-row attention/norm/FC shapes.
    assert max(cursors) / 8 > 0

    local_bitmaps = {}
    for rank in range(RANKS):
        generator = torch.Generator().manual_seed(900 + rank)
        bits = torch.randint(
            0, 2, (cursors[rank],), generator=generator, dtype=torch.uint8
        ).bool()
        local_bitmaps[rank] = bitmap.pack_bools(bits)

    start = time.perf_counter()
    total = 0
    for rank, local_bitmap in local_bitmaps.items():
        counts = count_local_changes(table, rank, local_bitmap)
        assert counts.numel() == table.tensor_count
        assert counts.device == local_bitmap.device
        assert bool((counts >= 0).all())
        total += int(counts.sum().item())
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"vectorized counting all ranks took {elapsed:.3f}s"

    expected = sum(
        bitmap.popcount(local_bitmaps[rank], cursors[rank])
        for rank in range(RANKS)
    )
    assert total == expected

class _PeakTensorBytes:
    """TorchDispatchMode tracking live output-tensor bytes of aten ops."""

    def __init__(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        self._base = TorchDispatchMode
        # Dynamically mixed below; keep class simple by delegating in a factory.

    @staticmethod
    def run(fn):
        from torch.utils._python_dispatch import TorchDispatchMode

        state = {"current": 0, "peak": 0, "max_single": 0}

        class Mode(TorchDispatchMode):
            def _release(self, nbytes):
                state["current"] -= nbytes

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                seen = set()

                def visit(value):
                    if isinstance(value, torch.Tensor):
                        if id(value) in seen:
                            return
                        seen.add(id(value))
                        nbytes = value.numel() * value.element_size()
                        if nbytes:
                            state["current"] += nbytes
                            state["max_single"] = max(
                                state["max_single"], nbytes
                            )
                            state["peak"] = max(state["peak"], state["current"])
                            weakref.finalize(value, self._release, nbytes)
                    elif isinstance(value, (tuple, list)):
                        for item in value:
                            visit(item)

                visit(out)
                return out

        with Mode():
            result = fn()
        return result, state


def test_scale_popcount_ranges_temp_bounded_for_256mib_bitmap():
    from coda.delta_sync import bitmap

    chunk_bytes = bitmap._POPCOUNT_CHUNK_BYTES
    assert chunk_bytes <= 64 * 1024 * 1024

    def run(num_bytes: int):
        # Stride-0 expanded bitmap: reports num_bytes elements with 1-byte
        # storage, so the test does not allocate the full bitmap.
        packed = torch.full((1,), 0xFF, dtype=torch.uint8).expand(num_bytes)
        generator = torch.Generator().manual_seed(23)
        count = 64
        starts = torch.randint(
            0, num_bytes * 8, (count,), generator=generator, dtype=torch.int64
        )
        lengths = (
            torch.rand(count, generator=generator)
            * (num_bytes * 8 - starts + 1)
        ).long()
        starts[0], lengths[0] = 0, num_bytes * 8
        result, state = _PeakTensorBytes.run(
            lambda: bitmap.popcount_ranges(packed, starts, lengths)
        )
        assert torch.equal(result, lengths)
        return state

    small = run(64 * 1024 * 1024)
    large = run(256 * 1024 * 1024)
    assert large["peak"] <= 32 * chunk_bytes
    assert large["max_single"] <= 10 * chunk_bytes
    assert large["peak"] <= small["peak"] + 8 * chunk_bytes
