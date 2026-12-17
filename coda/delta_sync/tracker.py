"""Optimizer step hooks that accumulate per-shard change bitmaps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence

import torch

from coda.delta_sync import bitmap

_VIEW_DTYPE_BY_PARAM_DTYPE = {
    torch.bfloat16: torch.int16,
    torch.float32: torch.int32,
}


def view_dtype_for_param_dtype(param_dtype: torch.dtype) -> torch.dtype:
    """Return the integer view dtype with the same width and bit pattern."""
    try:
        return _VIEW_DTYPE_BY_PARAM_DTYPE[param_dtype]
    except KeyError as exc:
        raise ValueError(
            f"unsupported parameter dtype for bitmap comparison: {param_dtype}; "
            "expected torch.bfloat16 or torch.float32"
        ) from exc


@dataclass(frozen=True, slots=True)
class ShardEntry:
    """One optimizer shard laid out inside a bucket-local bitmap.

    ``optimizer_shard`` is the BF16/FP32 shard view passed to the inner
    optimizer under the precision-aware Chunked offload path (it is the model
    parameter shard itself, not a separate copy).  Its ``numel()`` must equal
    ``bit_length``.  ``gbuf_local_range`` is the half-open element range inside
    the rank-local bucket bitmap.
    """

    shard_id: int
    optimizer_shard: torch.nn.Parameter
    gbuf_idx: int
    bucket_id: int
    gbuf_local_range: tuple[int, int]
    param_range: tuple[int, int]
    view_dtype: torch.dtype

    @property
    def bit_length(self) -> int:
        return self.gbuf_local_range[1] - self.gbuf_local_range[0]


class DeltaBitmapTracker:
    """Accumulates changed-element bitmaps from inner optimizer step hooks.

    The tracker is attached to the inner optimizer (for example TE ``FusedAdam``
    inside ``ChunkedOptimizerStateOffloader``).  Chunk offload swaps
    ``optimizer.param_groups`` around ``optimizer.step()``; the hooks therefore
    only consider the parameters present in the current ``param_groups``.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        entries: Sequence[ShardEntry],
        bucket_bit_lengths: Optional[Mapping[int, int]] = None,
        *,
        snapshot_budget_bytes: Optional[int] = None,
        on_budget_exceeded: Optional[Callable[[tuple[ShardEntry, ...]], None]] = None,
        comparison_tile_bits: int = 1 << 20,
    ) -> None:
        self.optimizer = optimizer
        self.entries = tuple(entries)
        if snapshot_budget_bytes is not None and snapshot_budget_bytes < 0:
            raise ValueError("snapshot_budget_bytes must be non-negative")
        if comparison_tile_bits <= 0:
            raise ValueError("comparison_tile_bits must be positive")
        self.snapshot_budget_bytes = snapshot_budget_bytes
        self._on_budget_exceeded = on_budget_exceeded
        self.comparison_tile_bits = comparison_tile_bits
        self._validate_entries()

        self._shard_positions: dict[int, int] = {
            entry.shard_id: position for position, entry in enumerate(self.entries)
        }
        self._entries_by_param_id: dict[int, ShardEntry] = {
            id(entry.optimizer_shard): entry for entry in self.entries
        }
        if bucket_bit_lengths is None:
            derived: dict[int, int] = {}
            for entry in self.entries:
                end = entry.gbuf_local_range[1]
                derived[entry.bucket_id] = max(derived.get(entry.bucket_id, 0), end)
            bucket_bit_lengths = derived
        self.bucket_bit_lengths: dict[int, int] = dict(bucket_bit_lengths)
        for entry in self.entries:
            if entry.gbuf_local_range[1] > self.bucket_bit_lengths[entry.bucket_id]:
                raise ValueError(
                    f"shard {entry.shard_id} range {entry.gbuf_local_range} exceeds "
                    f"bucket {entry.bucket_id} bit length "
                    f"{self.bucket_bit_lengths[entry.bucket_id]}"
                )

        self._device = (
            self.entries[0].optimizer_shard.device
            if self.entries
            else torch.device("cpu")
        )
        self._bucket_bitmaps: dict[int, torch.Tensor] = {
            bucket_id: bitmap.empty_bitmap(bit_length, device=self._device)
            for bucket_id, bit_length in self.bucket_bit_lengths.items()
        }
        self._step_covered_mask: list[bool] = [False] * len(self.entries)
        self._pending: list[tuple[ShardEntry, int, int]] = []
        self._scratch: Optional[torch.Tensor] = None
        self._hook_handles: list[torch.utils.hooks.RemovableHandle] = []
        self._attached = False

        self.round_invalidated = False
        self.fallback_shard_ids: set[int] = set()

    # ------------------------------------------------------------------
    # Validation and hook registration
    # ------------------------------------------------------------------
    def _validate_entries(self) -> None:
        seen_ids: set[int] = set()
        seen_shards: set[int] = set()
        seen_ranges: dict[int, list[tuple[int, int]]] = {}
        for entry in self.entries:
            if entry.shard_id in seen_ids:
                raise ValueError(f"duplicate shard_id {entry.shard_id}")
            seen_ids.add(entry.shard_id)
            shard = entry.optimizer_shard
            if not isinstance(shard, torch.Tensor):
                raise TypeError("optimizer_shard must be a torch.Tensor")
            if id(shard) in seen_shards:
                raise ValueError("the same optimizer_shard appears in multiple entries")
            seen_shards.add(id(shard))
            expected_view = view_dtype_for_param_dtype(shard.dtype)
            if entry.view_dtype != expected_view:
                raise ValueError(
                    f"view_dtype {entry.view_dtype} does not match param dtype "
                    f"{shard.dtype}; expected {expected_view}"
                )
            if entry.gbuf_local_range[0] < 0 or entry.bit_length < 0:
                raise ValueError(f"invalid gbuf_local_range {entry.gbuf_local_range}")
            if entry.param_range != (0, shard.numel()):
                raise ValueError(
                    f"shard {entry.shard_id} param_range {entry.param_range} must equal "
                    f"(0, optimizer shard numel {shard.numel()})"
                )
            if entry.bit_length != shard.numel():
                raise ValueError(
                    f"shard {entry.shard_id} bit_length {entry.bit_length} must equal "
                    f"optimizer shard numel {shard.numel()}"
                )
            for start, end in seen_ranges.setdefault(entry.bucket_id, []):
                if entry.gbuf_local_range[0] < end and start < entry.gbuf_local_range[1]:
                    raise ValueError(
                        f"overlapping bucket ranges in bucket {entry.bucket_id}: "
                        f"({start},{end}) and {entry.gbuf_local_range}"
                    )
            seen_ranges[entry.bucket_id].append(entry.gbuf_local_range)
        devices = {entry.optimizer_shard.device for entry in self.entries}
        if len(devices) > 1:
            raise ValueError(f"all optimizer shards must be on one device, got {devices}")

    def attach(self) -> "DeltaBitmapTracker":
        if self._attached:
            return self
        self._hook_handles.append(
            self.optimizer.register_step_pre_hook(self._step_pre_hook)
        )
        self._hook_handles.append(
            self.optimizer.register_step_post_hook(self._step_post_hook)
        )
        self._attached = True
        return self

    def remove_hooks(self) -> None:
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        self._attached = False

    # ------------------------------------------------------------------
    # Step hooks
    # ------------------------------------------------------------------
    def _selected_entries(self) -> list[ShardEntry]:
        selected: list[ShardEntry] = []
        seen: set[int] = set()
        for group in self.optimizer.param_groups:
            for param in group["params"]:
                entry = self._entries_by_param_id.get(id(param))
                if entry is None or id(param) in seen:
                    continue
                seen.add(id(param))
                selected.append(entry)
        return selected

    def _validate_param_dtype(self, entry: ShardEntry) -> None:
        shard = entry.optimizer_shard
        expected = view_dtype_for_param_dtype(shard.dtype)
        if entry.view_dtype != expected:
            raise ValueError(
                f"view_dtype {entry.view_dtype} does not match current param dtype "
                f"{shard.dtype}; expected {expected}"
            )
        if shard.device != self._device:
            raise ValueError(
                f"optimizer shard device {shard.device} changed from {self._device}"
            )

    def _step_pre_hook(self, optimizer, args, kwargs) -> None:
        del optimizer, args, kwargs
        selected = self._selected_entries()
        self._pending = []
        if not selected:
            return

        for entry in selected:
            self._validate_param_dtype(entry)

        total_bytes = sum(
            entry.optimizer_shard.numel() * entry.optimizer_shard.element_size()
            for entry in selected
        )
        if (
            self.snapshot_budget_bytes is not None
            and total_bytes > self.snapshot_budget_bytes
        ):
            for entry in selected:
                self.fallback_shard_ids.add(entry.shard_id)
                self._step_covered_mask[self._shard_positions[entry.shard_id]] = True
            if self._on_budget_exceeded is not None:
                self._on_budget_exceeded(tuple(selected))
            return

        self._ensure_scratch(total_bytes)
        assert self._scratch is not None
        cursor = 0
        for entry in selected:
            raw = _raw_bytes(entry.optimizer_shard)
            nbytes = raw.numel()
            start = cursor
            self._scratch[start : start + nbytes] = raw
            self._pending.append((entry, start, nbytes))
            cursor = _align4(start + nbytes)

    def _step_post_hook(self, optimizer, args, kwargs) -> None:
        del optimizer, args, kwargs
        if not self._pending:
            return
        assert self._scratch is not None
        for entry, start, nbytes in self._pending:
            self._validate_param_dtype(entry)
            shard = entry.optimizer_shard
            view_dtype = entry.view_dtype
            old_view = self._scratch[start : start + nbytes].view(view_dtype)
            new_view = _raw_bytes(shard).view(view_dtype)
            numel = shard.numel()
            dst = self._bucket_bitmaps[entry.bucket_id]
            for tile_start in range(0, numel, self.comparison_tile_bits):
                tile_length = min(self.comparison_tile_bits, numel - tile_start)
                changed = (
                    old_view[tile_start : tile_start + tile_length]
                    != new_view[tile_start : tile_start + tile_length]
                )
                bitmap.or_bool_mask(
                    dst,
                    entry.gbuf_local_range[0] + tile_start,
                    changed,
                )
            self._step_covered_mask[self._shard_positions[entry.shard_id]] = True
        self._pending = []

    def _ensure_scratch(self, total_bytes: int) -> None:
        capacity = 0 if self._scratch is None else self._scratch.numel()
        if capacity >= total_bytes and self._scratch is not None:
            return
        self._scratch = torch.empty(
            total_bytes, dtype=torch.uint8, device=self._device
        )

    # ------------------------------------------------------------------
    # Step / round lifecycle
    # ------------------------------------------------------------------
    def begin_step(self) -> None:
        """Reset step-level coverage only; round bitmaps stay accumulated."""
        self._step_covered_mask = [False] * len(self.entries)
        self._pending = []

    def end_step(self, step_succeeded: bool, has_qat: bool = False) -> None:
        self._pending = []
        if not step_succeeded or has_qat:
            self.round_invalidated = True
            return
        if self.entries and not all(self._step_covered_mask):
            self.round_invalidated = True

    def mark_invalidated(self) -> None:
        self.round_invalidated = True
        self._pending = []

    def commit_round(self) -> None:
        """Clear accumulated bitmaps and sticky per-round state after commit."""
        for bitmap_tensor in self._bucket_bitmaps.values():
            bitmap_tensor.zero_()
        self._step_covered_mask = [False] * len(self.entries)
        self._pending = []
        self.round_invalidated = False
        self.fallback_shard_ids.clear()

    # ------------------------------------------------------------------
    # Read-side accessors
    # ------------------------------------------------------------------
    def local_bitmap(self, bucket_id: int) -> torch.Tensor:
        return self._bucket_bitmaps[bucket_id]

    @property
    def bucket_bitmaps(self) -> Mapping[int, torch.Tensor]:
        return self._bucket_bitmaps

    @property
    def step_covered_mask(self) -> tuple[bool, ...]:
        return tuple(self._step_covered_mask)

    def bucket_popcount(self, bucket_id: int) -> int:
        return bitmap.popcount(
            self._bucket_bitmaps[bucket_id], self.bucket_bit_lengths[bucket_id]
        )


def _raw_bytes(param: torch.Tensor) -> torch.Tensor:
    flat = param.detach().reshape(-1)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    return flat.view(torch.uint8)


def _align4(value: int) -> int:
    return (value + 3) & ~3
