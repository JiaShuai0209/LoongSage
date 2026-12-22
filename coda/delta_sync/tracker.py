"""Optimizer step hooks that accumulate per-shard change bitmaps.

Bucket keys are ``(gbuf_idx, bucket_id)`` so buckets from different gradient
buffers/sub-optimizers stay distinct inside one rank's bitmap.  Megatron's
distributed optimizer locates a bucket by ``(gbuf_index, dtype, bucket_index)``;
this tracker is attached to one inner optimizer whose dtype is uniform, so the
dtype component is implicit in the tracked shards.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence

import torch

from coda.delta_sync import bitmap, kernels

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


BucketKey = tuple[int, int]


@dataclass(frozen=True, slots=True)
class ShardEntry:
    """One optimizer shard laid out inside a bucket-local bitmap.

    ``optimizer_shard`` is the BF16/FP32 shard view passed to the inner
    optimizer under the precision-aware Chunked offload path (it is the model
    parameter shard itself, not a separate copy).  Its ``numel()`` must equal
    ``bit_length``.  ``gbuf_local_range`` is the half-open element range inside
    the rank-local bucket bitmap.  ``param_range`` is the half-open element
    range of this shard inside its full Megatron parameter (from the
    distributed optimizer param range map); only its length is validated to
    equal ``optimizer_shard.numel()``.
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

    @property
    def bucket_key(self) -> BucketKey:
        return (self.gbuf_idx, self.bucket_id)


class DeltaBitmapTracker:
    """Accumulates changed-element bitmaps from inner optimizer step hooks.

    The tracker is attached to the inner optimizer (for example TE ``FusedAdam``
    inside ``ChunkedOptimizerStateOffloader``).  Chunk offload swaps
    ``optimizer.param_groups`` around ``optimizer.step()``; the hooks therefore
    only consider the parameters present in the current ``param_groups``.

    All buckets share one packed rank-local bitmap (``rank_bitmap``).  Buckets
    are keyed by ``BucketKey = (gbuf_idx, bucket_id)`` (rank-local unique).
    Bucket starts are aligned to 8-bit byte boundaries and recorded in
    ``bucket_bit_offsets``; a bit at ``local_bit`` inside a bucket lives at
    bit ``rank_bit_offset(bucket_key, local_bit)`` of ``rank_bitmap``.  The
    per-bucket accessors return views into that single bitmap.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        entries: Sequence[ShardEntry],
        bucket_bit_lengths: Optional[Mapping[BucketKey, int]] = None,
        *,
        snapshot_budget_bytes: Optional[int] = None,
        on_budget_exceeded: Optional[Callable[[tuple[ShardEntry, ...]], None]] = None,
        comparison_tile_bits: int = 1 << 20,
        additional_optimizers: Sequence[torch.optim.Optimizer] = (),
    ) -> None:
        self.optimizer = optimizer
        self.optimizers = (optimizer, *tuple(additional_optimizers))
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
            derived: dict[BucketKey, int] = {}
            for entry in self.entries:
                end = entry.gbuf_local_range[1]
                key = entry.bucket_key
                derived[key] = max(derived.get(key, 0), end)
            bucket_bit_lengths = derived
        else:
            bucket_bit_lengths = {
                _normalize_bucket_key(key): length
                for key, length in bucket_bit_lengths.items()
            }
        self.bucket_bit_lengths: dict[BucketKey, int] = dict(bucket_bit_lengths)
        for entry in self.entries:
            key = entry.bucket_key
            if key not in self.bucket_bit_lengths:
                raise ValueError(
                    f"bucket {key} for shard {entry.shard_id} has no bit length"
                )
            if entry.gbuf_local_range[1] > self.bucket_bit_lengths[key]:
                raise ValueError(
                    f"shard {entry.shard_id} range {entry.gbuf_local_range} exceeds "
                    f"bucket {key} bit length "
                    f"{self.bucket_bit_lengths[key]}"
                )

        for bucket_id, bit_length in self.bucket_bit_lengths.items():
            if bit_length < 0:
                raise ValueError(
                    f"bucket {bucket_id} bit length must be non-negative, got {bit_length}"
                )
        self._device = (
            self.entries[0].optimizer_shard.device
            if self.entries
            else torch.device("cpu")
        )
        self.bucket_bit_offsets: dict[BucketKey, int] = {}
        cursor = 0
        for bucket_id in sorted(self.bucket_bit_lengths):
            cursor = _align8(cursor)
            self.bucket_bit_offsets[bucket_id] = cursor
            cursor += self.bucket_bit_lengths[bucket_id]
        self.rank_bit_length = cursor
        # Backing storage is padded to 4 bytes so Triton can atomically OR
        # 32-bit words while the public bitmap keeps its exact byte length.
        aligned_bytes = kernels.aligned_bitmap_bytes(cursor)
        self._rank_bitmap_storage = torch.zeros(
            aligned_bytes, dtype=torch.uint8, device=self._device
        )
        self._rank_bitmap = self._rank_bitmap_storage[
            : bitmap.packed_bytes(cursor)
        ]
        self._step_covered_mask: list[bool] = [False] * len(self.entries)
        self._pending: list[tuple[ShardEntry, int, int]] = []
        self._scratch: Optional[torch.Tensor] = None
        self._hook_handles: list[torch.utils.hooks.RemovableHandle] = []
        self._attached = False

        self.round_invalidated = False
        self.fallback_shard_ids: set[int] = set()
        self._pending_commit: Optional[tuple[int, int]] = None
        self._ever_bound_commit = False
        self._hook_cpu_seconds = 0.0
        self._hook_event_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._hook_timer_token = None

    # ------------------------------------------------------------------
    # Validation and hook registration
    # ------------------------------------------------------------------
    def _validate_entries(self) -> None:
        seen_ids: set[int] = set()
        seen_shards: set[int] = set()
        seen_ranges: dict[BucketKey, list[tuple[int, int]]] = {}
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
            param_start, param_end = entry.param_range
            if param_start < 0 or param_end < param_start:
                raise ValueError(
                    f"shard {entry.shard_id} has invalid param_range "
                    f"{entry.param_range}"
                )
            if param_end - param_start != shard.numel():
                raise ValueError(
                    f"shard {entry.shard_id} param_range {entry.param_range} length "
                    f"{param_end - param_start} must equal optimizer shard numel "
                    f"{shard.numel()}"
                )
            if entry.bit_length != shard.numel():
                raise ValueError(
                    f"shard {entry.shard_id} bit_length {entry.bit_length} must equal "
                    f"optimizer shard numel {shard.numel()}"
                )
            bucket_key = entry.bucket_key
            for start, end in seen_ranges.setdefault(bucket_key, []):
                if entry.gbuf_local_range[0] < end and start < entry.gbuf_local_range[1]:
                    raise ValueError(
                        f"overlapping bucket ranges in bucket {bucket_key}: "
                        f"({start},{end}) and {entry.gbuf_local_range}"
                    )
            seen_ranges[bucket_key].append(entry.gbuf_local_range)
        devices = {entry.optimizer_shard.device for entry in self.entries}
        if len(devices) > 1:
            raise ValueError(f"all optimizer shards must be on one device, got {devices}")

    def attach(self) -> "DeltaBitmapTracker":
        if self._attached:
            return self
        for optimizer in self.optimizers:
            self._hook_handles.append(
                optimizer.register_step_pre_hook(self._step_pre_hook)
            )
            self._hook_handles.append(
                optimizer.register_step_post_hook(self._step_post_hook)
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
    def _selected_entries(self, optimizer=None) -> list[ShardEntry]:
        selected: list[ShardEntry] = []
        seen: set[int] = set()
        target = self.optimizer if optimizer is None else optimizer
        for group in target.param_groups:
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

    def _hook_timer_begin(self):
        if self._device.type == "cuda" and torch.cuda.is_available():
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            return ("cuda", start)
        return ("cpu", time.perf_counter())

    def _hook_timer_end(self, token) -> None:
        if token is None:
            return
        if token[0] == "cuda":
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self._hook_event_pairs.append((token[1], end))
        else:
            self._hook_cpu_seconds += time.perf_counter() - token[1]

    def consume_hook_seconds(self) -> float:
        """Return and reset accumulated optimizer-hook timing since last call."""
        total = self._hook_cpu_seconds
        self._hook_cpu_seconds = 0.0
        if self._hook_event_pairs:
            for start, end in self._hook_event_pairs:
                end.synchronize()
                total += start.elapsed_time(end) / 1000.0
            self._hook_event_pairs.clear()
        return float(total)

    def _step_pre_hook(self, optimizer, args, kwargs) -> None:
        del args, kwargs
        self._hook_timer_token = self._hook_timer_begin()
        selected = self._selected_entries(optimizer)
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

        scratch_total = 0
        for entry in selected:
            scratch_total = _align4(
                scratch_total
                + entry.optimizer_shard.numel()
                * entry.optimizer_shard.element_size()
            )
        self._ensure_scratch(scratch_total)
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
        try:
            self._step_post_hook_body()
        finally:
            token = self._hook_timer_token
            self._hook_timer_token = None
            self._hook_timer_end(token)

    def _step_post_hook_body(self) -> None:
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
            base_offset = self.rank_bit_offset(
                entry.bucket_key, entry.gbuf_local_range[0]
            )
            kernels.compare_or_bitmap(
                old_view,
                new_view,
                self._rank_bitmap,
                base_offset,
                bitmap_storage=self._rank_bitmap_storage,
                tile_bits=self.comparison_tile_bits,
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
        self._pending_commit = None

    @property
    def pending_commit(self) -> Optional[tuple[int, int]]:
        """The (target_version, attempt_id) pair this round expects to commit."""
        return self._pending_commit

    def prepare_round(self, target_version: int, attempt_id: int) -> None:
        """Bind the bitmap to the round identity that may clear it."""
        self._pending_commit = (int(target_version), int(attempt_id))
        self._ever_bound_commit = True

    def commit_round(
        self,
        target_version: Optional[int] = None,
        attempt_id: Optional[int] = None,
    ) -> bool:
        """Clear bitmaps only for the exact pending (target, attempt) round.

        Production commit barriers pass both identifiers.  When a round was
        prepared, any stale or repeated commit (including one without ids)
        leaves the bitmap and pending identity untouched.  Calling without
        identifiers is the legacy helper path used before round binding.
        """
        if target_version is None and attempt_id is None:
            if self._pending_commit is not None or self._ever_bound_commit:
                return False
            self._clear_round_state()
            return True
        if target_version is None or attempt_id is None:
            return False
        wanted = (int(target_version), int(attempt_id))
        if self._pending_commit != wanted:
            return False
        self._clear_round_state()
        return True

    def _clear_round_state(self) -> None:
        self._rank_bitmap.zero_()
        self._step_covered_mask = [False] * len(self.entries)
        self._pending = []
        self.round_invalidated = False
        self.fallback_shard_ids.clear()
        self._pending_commit = None

    # ------------------------------------------------------------------
    # Read-side accessors
    # ------------------------------------------------------------------
    def _bucket_view(self, bucket_key: BucketKey) -> torch.Tensor:
        key = _normalize_bucket_key(bucket_key)
        if key not in self.bucket_bit_offsets:
            raise KeyError(f"unknown bucket key {key}")
        offset = self.bucket_bit_offsets[key]
        if offset % 8 != 0:
            raise AssertionError("bucket offsets must be byte aligned")
        start_byte = offset // 8
        num_bytes = bitmap.packed_bytes(self.bucket_bit_lengths[key])
        return self._rank_bitmap[start_byte : start_byte + num_bytes]

    @property
    def rank_bitmap(self) -> torch.Tensor:
        """Single packed bitmap covering all buckets for this rank."""
        return self._rank_bitmap

    def resident_memory_bytes(self) -> tuple[int, int]:
        """Return (bitmap_bytes, scratch_upper_bound_bytes) for this rank."""
        bitmap_bytes = int(self._rank_bitmap_storage.numel())
        if self.snapshot_budget_bytes is not None:
            return bitmap_bytes, int(self.snapshot_budget_bytes)
        scratch_total = 0
        for entry in self.entries:
            shard = entry.optimizer_shard
            scratch_total = _align4(
                scratch_total + shard.numel() * shard.element_size()
            )
        return bitmap_bytes, int(scratch_total)

    def rank_bit_offset(self, bucket_key: BucketKey, local_bit: int) -> int:
        """Convert a bucket-local bit index to the rank-local bitmap bit index."""
        key = _normalize_bucket_key(bucket_key)
        if key not in self.bucket_bit_offsets:
            raise KeyError(f"unknown bucket key {key}")
        if local_bit < 0 or local_bit > self.bucket_bit_lengths[key]:
            raise ValueError(
                f"local bit {local_bit} outside bucket {key} range "
                f"[0, {self.bucket_bit_lengths[key]}]"
            )
        return self.bucket_bit_offsets[key] + local_bit

    def local_bitmap(self, bucket_key: BucketKey) -> torch.Tensor:
        """View of one bucket's packed bits inside ``rank_bitmap``."""
        return self._bucket_view(bucket_key)

    @property
    def bucket_bitmaps(self) -> Mapping[BucketKey, torch.Tensor]:
        """Mapping of bucket key to views into ``rank_bitmap``."""
        return {
            bucket_key: self._bucket_view(bucket_key)
            for bucket_key in self.bucket_bit_offsets
        }

    @property
    def bucket_local_ranges(self) -> Mapping[BucketKey, tuple[int, int]]:
        """Half-open rank-local valid bit range of every bucket."""
        return {
            key: (
                self.bucket_bit_offsets[key],
                self.bucket_bit_offsets[key] + self.bucket_bit_lengths[key],
            )
            for key in self.bucket_bit_offsets
        }

    @property
    def valid_local_ranges(self) -> tuple[tuple[int, int], ...]:
        """All bucket valid ranges in rank-local coordinates, sorted by offset."""
        return tuple(
            self.bucket_local_ranges[key]
            for key in sorted(self.bucket_bit_offsets, key=self.bucket_bit_offsets.get)
        )

    @property
    def shard_local_ranges(self) -> Mapping[int, tuple[int, int]]:
        """Half-open rank-local bit range of every shard (``gbuf_local_range``)."""
        result: dict[int, tuple[int, int]] = {}
        for entry in self.entries:
            offset = self.bucket_bit_offsets[entry.bucket_key]
            result[entry.shard_id] = (
                offset + entry.gbuf_local_range[0],
                offset + entry.gbuf_local_range[1],
            )
        return result

    @property
    def step_covered_mask(self) -> tuple[bool, ...]:
        return tuple(self._step_covered_mask)

    def bucket_popcount(self, bucket_key: BucketKey) -> int:
        key = _normalize_bucket_key(bucket_key)
        return bitmap.popcount(
            self._bucket_view(key), self.bucket_bit_lengths[key]
        )


def _raw_bytes(param: torch.Tensor) -> torch.Tensor:
    flat = param.detach().reshape(-1)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    return flat.view(torch.uint8)


def _align4(value: int) -> int:
    return (value + 3) & ~3


def _align8(value: int) -> int:
    return (value + 7) & ~7


def _normalize_bucket_key(bucket_key) -> BucketKey:
    if isinstance(bucket_key, tuple) and len(bucket_key) == 2:
        return (int(bucket_key[0]), int(bucket_key[1]))
    raise TypeError(
        f"bucket key must be (gbuf_idx, bucket_id) tuple, got {bucket_key!r}"
    )
