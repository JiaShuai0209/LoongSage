"""Mapping-aware unique contribution table for HF output tensors.

Coordinates:

* **local bitmap bit** -- a 1-bit slot in one training rank's single local
  bitmap.  Every rank owns one dense packed bitmap; bit offsets are element
  indices into it.  ``BitRegion.local_bit_offset`` is exactly this rank-local
  bit coordinate.  Buckets from ``DeltaBitmapTracker`` are concatenated in
  that bitmap with 8-bit-aligned starts; use
  ``tracker.rank_bit_offset(bucket_id, local_bit)`` to convert a bucket-local
  offset into it.  ``BitRegion.rank`` is always the rank **within the training
  communication group** (group-local rank), not the global rank; distributed
  collectives and point-to-point peers must convert it to global ranks when
  the group is a subgroup.
* **model shard** -- a contiguous row-major view of a Megatron parameter or an
  optimizer shard.  TP/ETP shards are disjoint slices of the full parameter and
  EP ranks own disjoint global experts.
* **HF output** -- the final HuggingFace output tensor after renames and vocab
  truncation; bit offset ``i`` marks element ``i`` of its flattened row-major
  layout.

``BitRegion`` maps a rectangular block between the local bitmap and the HF
output with per-dimension strides on both sides, so one region describes a
whole TP slice (including row-parallel column slices and interleaved QKV rows)
without an element-wise index table.

A tensor's regions must cover every HF element exactly once across all ranks.
Ranks that hold duplicate copies (replicated parameters across TP, or the same
parameter in a tied output) are handled by naming exactly one owner copy.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import struct
from dataclasses import dataclass, replace
from typing import Iterable, Iterator, Mapping, Optional, Sequence

import torch

from coda.delta_sync.types import FullSendReason


class ContributionError(ValueError):
    """Raised when a contribution table is malformed or does not cover exactly."""


@dataclass(frozen=True, slots=True)
class BitRegion:
    """Rectangular mapping between one rank's local bitmap and an HF output."""

    rank: int
    local_bit_offset: int
    hf_bit_offset: int
    dims: tuple[int, ...]
    local_strides: tuple[int, ...]
    hf_strides: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.rank < 0:
            raise ContributionError(f"rank must be non-negative, got {self.rank}")
        if self.local_bit_offset < 0 or self.hf_bit_offset < 0:
            raise ContributionError("bit offsets must be non-negative")
        if len(self.dims) != len(self.local_strides) or len(self.dims) != len(
            self.hf_strides
        ):
            raise ContributionError("dims and strides must have the same length")
        for dim in self.dims:
            if dim < 0:
                raise ContributionError(f"negative dimension in dims: {self.dims}")
        for stride in (*self.local_strides, *self.hf_strides):
            if stride < 0:
                raise ContributionError("strides must be non-negative")

    @property
    def bit_length(self) -> int:
        return math.prod(self.dims)

    @property
    def local_max_end(self) -> int:
        if self.bit_length == 0:
            return self.local_bit_offset
        span = sum((d - 1) * s for d, s in zip(self.dims, self.local_strides))
        return self.local_bit_offset + span + 1


@dataclass(frozen=True, slots=True)
class OutputTensorSpec:
    """One final HF output tensor participating in a sync round."""

    tensor_id: int
    hf_name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    full_send_reason: Optional[FullSendReason] = None
    group_ids: tuple[str, ...] = ()

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def bit_length(self) -> int:
        return self.numel

    @property
    def elem_bytes(self) -> int:
        return _element_size(self.dtype)

    @property
    def countable(self) -> bool:
        return self.full_send_reason is None


@dataclass(frozen=True, slots=True)
class ParallelCoords:
    """Group-local parallel coordinates of one training rank."""

    tp_rank: int = 0
    pp_rank: int = 0
    dp_cp_rank: int = 0
    dp_cp_size: int = 1
    ep_rank: int = 0
    ep_size: int = 1
    etp_size: int = 1


@dataclass(frozen=True, slots=True)
class ReplicatedOwner:
    """Canonical exporter coordinates for a replicated parameter.

    ``tp_rank`` is the TP copy the Bridge exporter actually emits;
    ``pp_rank`` is the pipeline stage that owns the parameter.  Every
    optimizer DP×CP shard of that canonical copy contributes its own slice.
    """

    tp_rank: int = 0
    pp_rank: int = 0


@dataclass(frozen=True, slots=True)
class LocalIntervals:
    """Precompiled contiguous local bit spans for one rank."""

    rank: int
    starts: torch.Tensor
    lengths: torch.Tensor
    tensor_ids: torch.Tensor


def compute_geometry_digest(table: "ContributionTable") -> str:
    """Deterministic digest of all tensor specs and ordered region geometry."""
    digest = hashlib.sha256()
    digest.update(struct.pack("<I", len(table.tensors)))
    for spec in table.tensors:
        digest.update(struct.pack("<II?", int(spec.tensor_id), len(spec.shape), spec.countable))
        name = spec.hf_name.encode("utf-8")
        digest.update(struct.pack("<I", len(name)))
        digest.update(name)
        digest.update(struct.pack("<I", len(str(spec.dtype))))
        digest.update(str(spec.dtype).encode("utf-8"))
        digest.update(struct.pack("<I", int(spec.full_send_reason.value) if spec.full_send_reason is not None else 0))
        for dim in spec.shape:
            digest.update(struct.pack("<q", int(dim)))
        regions = table.regions[spec.tensor_id]
        digest.update(struct.pack("<I", len(regions)))
        for region in regions:
            digest.update(
                struct.pack(
                    "<qqqII",
                    int(region.rank),
                    int(region.local_bit_offset),
                    int(region.hf_bit_offset),
                    len(region.dims),
                    len(region.local_strides),
                )
            )
            for value in (*region.dims, *region.local_strides, *region.hf_strides):
                digest.update(struct.pack("<q", int(value)))
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class ContributionTable:
    """Final output specs and the unique rank contributions for each."""

    tensors: tuple[OutputTensorSpec, ...]
    regions: tuple[tuple[BitRegion, ...], ...]
    local_intervals: tuple[LocalIntervals, ...] = ()
    geometry_digest: str = ""

    def get_geometry_digest(self) -> str:
        if self.geometry_digest:
            return self.geometry_digest
        return compute_geometry_digest(self)

    @property
    def tensor_count(self) -> int:
        return len(self.tensors)

    @property
    def tensor_ids(self) -> tuple[int, ...]:
        return tuple(spec.tensor_id for spec in self.tensors)

    def tensor(self, tensor_id: int) -> OutputTensorSpec:
        if not 0 <= tensor_id < len(self.tensors):
            raise KeyError(f"unknown tensor_id {tensor_id}")
        spec = self.tensors[tensor_id]
        if spec.tensor_id != tensor_id:
            raise KeyError(f"tensor_id {tensor_id} is not aligned with table order")
        return spec

    def regions_for(self, tensor_id: int) -> tuple[BitRegion, ...]:
        self.tensor(tensor_id)
        return self.regions[tensor_id]

    def countable_tensor_ids(self) -> tuple[int, ...]:
        return tuple(spec.tensor_id for spec in self.tensors if spec.countable)

    def required_rank_bit_lengths(self) -> dict[int, int]:
        lengths: dict[int, int] = {}
        for region_tuple in self.regions:
            for region in region_tuple:
                lengths[region.rank] = max(
                    lengths.get(region.rank, 0), region.local_max_end
                )
        return lengths

    def iter_contiguous_blocks(
        self, tensor_id: int
    ) -> Iterator[tuple[int, int, int, int]]:
        """Yield ``(rank, local_bit_offset, hf_bit_offset, bit_length)`` blocks."""
        for region in self.regions_for(tensor_id):
            yield from iter_region_blocks(region)

    def validate(
        self,
        local_bit_lengths: Optional[Mapping[int, int]] = None,
        local_valid_ranges: Optional[
            Mapping[int, Sequence[tuple[int, int]]]
        ] = None,
    ) -> None:
        """Validate tensor metadata, exact HF coverage and local coordinates.

        ``local_bit_lengths`` bounds each rank's total local bitmap bits.
        ``local_valid_ranges`` maps each rank to allowed half-open rank-local
        intervals (for example ``tracker.valid_local_ranges`` for bucket
        ranges or ``tracker.shard_local_ranges.values()`` for shard
        ``gbuf_local_range`` bounds); every region must lie completely inside
        one allowed interval, so bucket padding / adjacent bucket or shard
        boundaries cannot be crossed.
        """
        if len(self.tensors) != len(self.regions):
            raise ContributionError(
                "regions tuple must be aligned with tensors tuple"
            )
        seen_names: set[str] = set()
        for index, spec in enumerate(self.tensors):
            if spec.tensor_id != index:
                raise ContributionError(
                    f"tensor_id {spec.tensor_id} must equal table index {index}"
                )
            if spec.hf_name in seen_names:
                raise ContributionError(f"duplicate hf_name {spec.hf_name!r}")
            seen_names.add(spec.hf_name)
            _element_size(spec.dtype)
            region_tuple = self.regions[index]
            if local_bit_lengths is not None:
                for region in region_tuple:
                    if region.rank not in local_bit_lengths:
                        raise ContributionError(
                            f"{spec.hf_name!r}: rank {region.rank} has no bucket bitmap"
                        )
                    limit = int(local_bit_lengths[region.rank])
                    if region.local_max_end > limit:
                        raise ContributionError(
                            f"{spec.hf_name!r}: local end {region.local_max_end} "
                            f"exceeds rank {region.rank} bucket bit length {limit}"
                        )
            if local_valid_ranges is not None:
                for region in region_tuple:
                    raw_ranges = local_valid_ranges.get(region.rank)
                    if not raw_ranges:
                        raise ContributionError(
                            f"{spec.hf_name!r}: rank {region.rank} has no valid "
                            f"local bucket/shard ranges"
                        )
                    ranges = tuple(
                        (int(start), int(end)) for start, end in raw_ranges
                    )
                    for start, end in ranges:
                        if start < 0 or end < start:
                            raise ContributionError(
                                f"invalid local valid range [{start}, {end})"
                            )
                    if not any(
                        start <= region.local_bit_offset
                        and region.local_max_end <= end
                        for start, end in ranges
                    ):
                        raise ContributionError(
                            f"{spec.hf_name!r}: local range "
                            f"[{region.local_bit_offset}, {region.local_max_end}) "
                            f"is not contained in any valid range {ranges} for "
                            f"rank {region.rank}"
                        )
            if not spec.countable:
                if region_tuple:
                    raise ContributionError(
                        f"full-send tensor {spec.hf_name!r} must not have contributions"
                    )
                continue
            _validate_exact_coverage(spec, region_tuple)


def _element_size(dtype: torch.dtype) -> int:
    fixed = {
        torch.bool: 1,
        torch.uint8: 1,
        torch.int8: 1,
        torch.float8_e4m3fn: 1,
        torch.int16: 2,
        torch.float16: 2,
        torch.bfloat16: 2,
        torch.int32: 4,
        torch.float32: 4,
        torch.int64: 8,
    }
    if dtype in fixed:
        return fixed[dtype]
    return torch.empty((), dtype=dtype).element_size()


def iter_region_blocks(
    region: BitRegion,
) -> Iterator[tuple[int, int, int, int]]:
    """Split a region into contiguous 1-D blocks in a deterministic order."""
    dims: list[int] = []
    local_strides: list[int] = []
    hf_strides: list[int] = []
    for dim, ls, hs in zip(region.dims, region.local_strides, region.hf_strides):
        if dim == 0:
            return
        if dim == 1:
            continue
        dims.append(dim)
        local_strides.append(ls)
        hf_strides.append(hs)
    if not dims:
        length = 1 if region.bit_length else 0
        if length:
            yield (region.rank, region.local_bit_offset, region.hf_bit_offset, 1)
        return
    if local_strides[-1] != 1 or hf_strides[-1] != 1:
        raise ContributionError(
            "region innermost dimension must be contiguous on both sides"
        )
    inner = dims[-1]
    if len(dims) == 1:
        yield (region.rank, region.local_bit_offset, region.hf_bit_offset, inner)
        return
    outer_dims = dims[:-1]
    outer_local = local_strides[:-1]
    outer_hf = hf_strides[:-1]
    for index in itertools.product(*(range(d) for d in outer_dims)):
        local_off = region.local_bit_offset
        hf_off = region.hf_bit_offset
        for i, ls, hs in zip(index, outer_local, outer_hf):
            local_off += i * ls
            hf_off += i * hs
        yield (region.rank, local_off, hf_off, inner)


def _region_grid_box(
    region: BitRegion, strides: list[int], sizes: list[int]
) -> list[tuple[int, int]]:
    """Map one region to an axis-aligned box in the common HF grid."""
    if region.bit_length == 0:
        return [(0, 1)] * len(sizes)
    active_dims = [
        (dim, stride)
        for dim, stride in zip(region.dims, region.hf_strides)
        if dim != 1
    ]
    seen_axes: set[int] = set()
    ranges = []
    for axis, stride in enumerate(strides):
        size = sizes[axis]
        digit = (region.hf_bit_offset // stride) % size
        ranges.append((digit, 1))
    for dim, stride in active_dims:
        if stride not in strides:
            raise ContributionError(
                f"stride {stride} in region {region} is not a grid stride {strides}"
            )
        axis = strides.index(stride)
        if axis in seen_axes:
            raise ContributionError("region maps two dimensions to the same axis")
        seen_axes.add(axis)
        size = sizes[axis]
        start_digit = (region.hf_bit_offset // stride) % size
        if start_digit + dim > size:
            raise ContributionError(
                f"region dimension of {dim} at stride {stride} crosses axis bound {size}"
            )
        ranges[axis] = (start_digit, dim)
    return ranges


def _grid_exact_cover(
    boxes: list[list[tuple[int, int]]], sizes: list[int], axis: int = 0
) -> bool:
    if axis == len(sizes) - 1:
        if not boxes:
            return False
        intervals = sorted(box[axis] for box in boxes)
        cursor = 0
        for start, length in intervals:
            if start != cursor:
                return False
            cursor += length
        return cursor == sizes[axis]
    boundaries = {0, sizes[axis]}
    for box in boxes:
        start, length = box[axis]
        boundaries.add(start)
        boundaries.add(start + length)
    bounds = sorted(boundaries)
    if bounds[0] != 0 or bounds[-1] != sizes[axis]:
        return False
    for left, right in zip(bounds, bounds[1:]):
        if right <= left:
            continue
        active = []
        for box in boxes:
            start, length = box[axis]
            if start <= left and right <= start + length:
                active.append(box)
        if not active:
            return False
        if not _grid_exact_cover(active, sizes, axis + 1):
            return False
    return True


def _validate_exact_coverage(
    spec: OutputTensorSpec, regions: tuple[BitRegion, ...]
) -> None:
    if spec.numel == 0:
        if regions and any(region.bit_length for region in regions):
            raise ContributionError(f"zero-element tensor {spec.hf_name!r} has regions")
        return
    if not regions:
        raise ContributionError(f"{spec.hf_name!r}: no contributions for {spec.numel} elements")
    stride_set: set[int] = {1}
    total_volume = 0
    active_regions: list[BitRegion] = []
    for region in regions:
        if region.rank < 0:
            raise ContributionError(f"invalid rank {region.rank} in {spec.hf_name!r}")
        active_dims = [
            (dim, stride)
            for dim, stride in zip(region.dims, region.hf_strides)
            if dim != 1
        ]
        for dim, stride in active_dims:
            if dim < 0 or stride <= 0:
                raise ContributionError(
                    f"{spec.hf_name!r}: invalid dimension/stride {(dim, stride)}"
                )
            stride_set.add(stride)
        max_hf = region.hf_bit_offset
        if region.bit_length:
            span = sum(
                (dim - 1) * stride
                for dim, stride in zip(region.dims, region.hf_strides)
                if dim != 1
            )
            max_hf = region.hf_bit_offset + span
        if max_hf >= spec.numel or region.hf_bit_offset >= spec.numel:
            raise ContributionError(
                f"{spec.hf_name!r}: region range [{region.hf_bit_offset}, {max_hf}] "
                f"outside HF range {spec.numel}"
            )
        volume = region.bit_length
        total_volume += volume
        if volume:
            active_regions.append(region)
    if total_volume != spec.numel:
        raise ContributionError(
            f"{spec.hf_name!r}: contributions overlap or leave HF elements uncovered "
            f"(volume {total_volume} != {spec.numel})"
        )

    strides = sorted(stride_set)
    sizes: list[int] = []
    for index, stride in enumerate(strides):
        next_stride = strides[index + 1] if index + 1 < len(strides) else spec.numel
        if next_stride % stride != 0:
            raise ContributionError(
                f"{spec.hf_name!r}: stride {stride} does not divide {next_stride}"
            )
        size = next_stride // stride
        if size <= 0:
            raise ContributionError(f"{spec.hf_name!r}: invalid grid axis size {size}")
        sizes.append(size)
    product = 1
    for size in sizes:
        product *= size
    if product != spec.numel:
        raise ContributionError(
            f"{spec.hf_name!r}: grid sizes {sizes} do not cover {spec.numel}"
        )

    boxes: list[list[tuple[int, int]]] = []
    for region in active_regions:
        try:
            box = _region_grid_box(region, strides, sizes)
        except ContributionError as exc:
            raise ContributionError(f"{spec.hf_name!r}: {exc}") from exc
        boxes.append(box)
    if not _grid_exact_cover(boxes, sizes):
        raise ContributionError(
            f"{spec.hf_name!r}: contributions overlap or leave HF elements uncovered"
        )


class ContributionTableBuilder:
    """Incrementally builds a :class:`ContributionTable`."""

    def __init__(self) -> None:
        self._specs: list[OutputTensorSpec] = []
        self._regions: list[list[BitRegion]] = []
        self._next_tensor_id = 0

    def add_tensor(
        self,
        hf_name: str,
        shape: Iterable[int],
        dtype: torch.dtype,
        *,
        full_send_reason: Optional[FullSendReason] = None,
        group_ids: tuple[str, ...] = (),
    ) -> int:
        tensor_id = self._next_tensor_id
        self._next_tensor_id += 1
        self._specs.append(
            OutputTensorSpec(
                tensor_id=tensor_id,
                hf_name=hf_name,
                shape=tuple(shape),
                dtype=dtype,
                full_send_reason=full_send_reason,
                group_ids=group_ids,
            )
        )
        self._regions.append([])
        return tensor_id

    def add_regions(self, tensor_id: int, regions: Iterable[BitRegion]) -> None:
        self._regions[tensor_id].extend(regions)

    def demote_uncovered_to_full(
        self, reason: FullSendReason = FullSendReason.TRACKER_UNAVAILABLE
    ) -> tuple[str, ...]:
        """Mark countable outputs with no non-empty regions as static FULL."""
        demoted: list[str] = []
        for tid, spec in enumerate(list(self._specs)):
            if spec.full_send_reason is not None:
                continue
            if any(region.bit_length for region in self._regions[tid]):
                continue
            self._specs[tid] = replace(spec, full_send_reason=reason)
            self._regions[tid] = []
            demoted.append(spec.hf_name)
        return tuple(demoted)

    def build(
        self,
        local_bit_lengths: Optional[Mapping[int, int]] = None,
        local_valid_ranges: Optional[
            Mapping[int, Sequence[tuple[int, int]]]
        ] = None,
    ) -> ContributionTable:
        """Build and validate the table; see ``ContributionTable.validate``."""
        table = ContributionTable(
            tensors=tuple(self._specs),
            regions=tuple(tuple(region_list) for region_list in self._regions),
        )
        table.validate(
            local_bit_lengths=local_bit_lengths,
            local_valid_ranges=local_valid_ranges,
        )
        intervals = compile_local_intervals(table)
        return ContributionTable(
            tensors=table.tensors,
            regions=table.regions,
            local_intervals=intervals,
            geometry_digest=compute_geometry_digest(table),
        )


# ---------------------------------------------------------------------------
# Mapping geometry helpers
# ---------------------------------------------------------------------------
def _contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    running = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = running
        running *= shape[i]
    return tuple(strides)


def direct_regions(rank: int, local_bit_offset: int, hf_shape: Sequence[int]) -> tuple[BitRegion, ...]:
    """A DirectMapping tensor owned contiguously by one rank."""
    shape = tuple(hf_shape)
    return (
        BitRegion(
            rank=rank,
            local_bit_offset=local_bit_offset,
            hf_bit_offset=0,
            dims=shape,
            local_strides=_contiguous_strides(shape),
            hf_strides=_contiguous_strides(shape),
        ),
    )


def replicated_regions(
    rank: int,
    local_bit_offset: int,
    numel: int,
    *,
    coords: ParallelCoords,
    owner: ReplicatedOwner,
    local_range: Optional[tuple[int, int]] = None,
) -> tuple[BitRegion, ...]:
    """Replicated tensor contribution for one optimizer DP×CP shard.

    Only the canonical exporter TP copy on the owning PP stage contributes;
    other TP copies and non-owner PP stages contribute nothing.  Optimizer
    DP×CP shards of the canonical copy each cover a disjoint slice given by
    ``local_range`` (defaults to the full tensor when ``dp_cp_size == 1``).
    """
    if coords.dp_cp_size <= 0 or not (0 <= coords.dp_cp_rank < coords.dp_cp_size):
        raise ValueError(f"invalid DP/CP coordinates: {coords}")
    if coords.pp_rank != owner.pp_rank or coords.tp_rank != owner.tp_rank:
        return ()
    if local_range is None:
        if coords.dp_cp_size != 1:
            raise ValueError(
                "local_range is required when optimizer DP/CP shards the tensor"
            )
        start, end = 0, numel
    else:
        start, end = local_range
        if not (0 <= start < end <= numel):
            raise ValueError(f"invalid local_range {local_range} for numel {numel}")
    length = end - start
    return (
        BitRegion(
            rank=rank,
            local_bit_offset=local_bit_offset,
            hf_bit_offset=start,
            dims=(length,),
            local_strides=(1,),
            hf_strides=(1,),
        ),
    )


def sharded_regions(
    rank: int,
    local_bit_offset: int,
    hf_shape: Sequence[int],
    shard_dim: int,
    tp_rank: int,
    tp_size: int,
) -> tuple[BitRegion, ...]:
    """Column/row parallel TP slice of an ND contiguous parameter."""
    shape = tuple(hf_shape)
    if not (0 <= shard_dim < len(shape)):
        raise ValueError(f"invalid shard_dim {shard_dim} for shape {shape}")
    if tp_size <= 0 or not (0 <= tp_rank < tp_size):
        raise ValueError(f"invalid tp rank/size: {tp_rank}/{tp_size}")
    if shape[shard_dim] % tp_size != 0:
        raise ValueError(
            f"shape {shape} dim {shard_dim} is not divisible by tp_size {tp_size}"
        )
    local_shape = list(shape)
    local_shape[shard_dim] //= tp_size
    local_shape_tuple = tuple(local_shape)
    tail = math.prod(shape[shard_dim + 1 :]) if shard_dim + 1 < len(shape) else 1
    hf_bit_offset = tp_rank * local_shape_tuple[shard_dim] * tail
    return (
        BitRegion(
            rank=rank,
            local_bit_offset=local_bit_offset,
            hf_bit_offset=hf_bit_offset,
            dims=local_shape_tuple,
            local_strides=_contiguous_strides(local_shape_tuple),
            hf_strides=_contiguous_strides(shape),
        ),
    )


def qkv_hf_shapes(
    *,
    num_heads: int,
    num_query_groups: int,
    head_size: int,
    hidden_size: int,
    output_gate: bool = False,
    is_bias: bool = False,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Shapes of the separate q/k/v HF tensors produced by QKVMapping."""
    if num_heads % num_query_groups != 0:
        raise ValueError(
            f"num_heads {num_heads} not divisible by num_query_groups {num_query_groups}"
        )
    q_rows = num_heads * (2 if output_gate else 1) * head_size
    kv_rows = num_query_groups * head_size
    if is_bias:
        return (q_rows,), (kv_rows,), (kv_rows,)
    return (q_rows, hidden_size), (kv_rows, hidden_size), (kv_rows, hidden_size)


def qkv_regions(
    *,
    rank: int,
    local_bit_offset: int,
    tp_rank: int,
    tp_size: int,
    num_heads: int,
    num_query_groups: int,
    head_size: int,
    hidden_size: int,
    output_gate: bool = False,
    is_bias: bool = False,
) -> tuple[tuple[BitRegion, ...], tuple[BitRegion, ...], tuple[BitRegion, ...]]:
    """Regions for one TP shard of an interleaved Megatron QKV parameter.

    Mirrors ``merge_qkv_weights`` / ``split_qkv_weights`` in the pinned Bridge
    (GQA group interleave ``[q..., (z...,) k, v]`` per query group; Q and Z
    are interleaved per head in the HF q tensor when ``output_gate`` is set).
    """
    if num_heads % num_query_groups != 0:
        raise ValueError("num_heads must be divisible by num_query_groups")
    if num_query_groups % tp_size != 0:
        raise ValueError("num_query_groups must be divisible by tp_size")
    if not (0 <= tp_rank < tp_size):
        raise ValueError(f"invalid tp_rank {tp_rank}")
    heads_per_group = num_heads // num_query_groups
    groups_local = num_query_groups // tp_size
    group_start = tp_rank * groups_local
    hidden = 1 if is_bias else hidden_size
    total_heads_per_group = (2 if output_gate else 1) * heads_per_group + 2
    group_stride = total_heads_per_group * head_size * hidden
    hpg_stride = head_size * hidden

    group_local_stride = group_stride
    hpg_local_stride = hpg_stride
    hs_local_stride = hidden

    q_regions: list[BitRegion] = []
    if output_gate:
        q_head_mult = 2
        q_group_hf_stride = heads_per_group * q_head_mult * head_size * hidden
        q_hpg_hf_stride = q_head_mult * head_size * hidden
        q_hf_base = group_start * q_group_hf_stride
        q_dims = (groups_local, heads_per_group, head_size, hidden)
        q_local_strides = (group_local_stride, hpg_local_stride, hs_local_stride, 1)
        q_hf_strides = (q_group_hf_stride, q_hpg_hf_stride, hidden, 1)
        q_regions.append(
            BitRegion(
                rank=rank,
                local_bit_offset=local_bit_offset,
                hf_bit_offset=q_hf_base,
                dims=q_dims,
                local_strides=q_local_strides,
                hf_strides=q_hf_strides,
            )
        )
        q_regions.append(
            BitRegion(
                rank=rank,
                local_bit_offset=local_bit_offset + heads_per_group * head_size * hidden,
                hf_bit_offset=q_hf_base + head_size * hidden,
                dims=q_dims,
                local_strides=q_local_strides,
                hf_strides=q_hf_strides,
            )
        )
    else:
        q_group_hf_stride = heads_per_group * head_size * hidden
        q_hpg_hf_stride = head_size * hidden
        q_hf_base = group_start * q_group_hf_stride
        q_regions.append(
            BitRegion(
                rank=rank,
                local_bit_offset=local_bit_offset,
                hf_bit_offset=q_hf_base,
                dims=(groups_local, heads_per_group, head_size, hidden),
                local_strides=(group_local_stride, hpg_local_stride, hs_local_stride, 1),
                hf_strides=(q_group_hf_stride, q_hpg_hf_stride, hidden, 1),
            )
        )

    kv_local_base_offset = (
        (2 if output_gate else 1) * heads_per_group * head_size * hidden
    )
    kv_dims = (groups_local, head_size, hidden)
    kv_local_strides = (group_local_stride, hs_local_stride, 1)
    kv_hf_strides = (head_size * hidden, hidden, 1)
    kv_hf_base = group_start * head_size * hidden
    k_regions = (
        BitRegion(
            rank=rank,
            local_bit_offset=local_bit_offset + kv_local_base_offset,
            hf_bit_offset=kv_hf_base,
            dims=kv_dims,
            local_strides=kv_local_strides,
            hf_strides=kv_hf_strides,
        ),
    )
    v_regions = (
        BitRegion(
            rank=rank,
            local_bit_offset=local_bit_offset + kv_local_base_offset + head_size * hidden,
            hf_bit_offset=kv_hf_base,
            dims=kv_dims,
            local_strides=kv_local_strides,
            hf_strides=kv_hf_strides,
        ),
    )
    return tuple(q_regions), k_regions, v_regions


def gdn_linear_separate_regions(
    *,
    rank: int,
    local_bit_offset: int,
    key_head_dim: int,
    value_head_dim: int,
    num_key_heads: int,
    num_value_heads: int,
    hidden_size: int,
    tp_rank: int,
    tp_size: int,
) -> tuple[tuple[BitRegion, ...], ...]:
    """Regions for one TP shard of Megatron's GDN ``in_proj`` mapped to the
    four separate HF tensors (``in_proj_qkv``, ``in_proj_z``, ``in_proj_b``,
    ``in_proj_a``) of :class:`GDNLinearMappingSeparate`.

    Local row order per TP rank mirrors ``split_gdn_linear_weights``:
    ``[q; k; v; z; b; a]`` with ``qk_dim/tp`` rows each for q and k,
    ``v_dim/tp`` for v and z, and ``num_value_heads/tp`` for b and a.
    """
    qk_dim = key_head_dim * num_key_heads
    v_dim = value_head_dim * num_value_heads
    qk_local = qk_dim // tp_size
    v_local = v_dim // tp_size
    nvh_local = num_value_heads // tp_size
    hidden = hidden_size

    def box(local_row: int, hf_row: int, rows: int) -> BitRegion:
        return BitRegion(
            rank=rank,
            local_bit_offset=local_bit_offset + local_row * hidden,
            hf_bit_offset=hf_row * hidden,
            dims=(rows, hidden),
            local_strides=(hidden, 1),
            hf_strides=(hidden, 1),
        )

    qkv = (
        box(0, tp_rank * qk_local, qk_local),
        box(qk_local, qk_dim + tp_rank * qk_local, qk_local),
        box(2 * qk_local, 2 * qk_dim + tp_rank * v_local, v_local),
    )
    z = (box(2 * qk_local + v_local, tp_rank * v_local, v_local),)
    b = (box(2 * qk_local + 2 * v_local, tp_rank * nvh_local, nvh_local),)
    a = (box(2 * qk_local + 2 * v_local + nvh_local, tp_rank * nvh_local, nvh_local),)
    return qkv, z, b, a


def gdn_linear_regions(
    *,
    rank: int,
    local_bit_offset: int,
    key_head_dim: int,
    value_head_dim: int,
    num_key_heads: int,
    num_value_heads: int,
    hidden_size: int,
    tp_rank: int,
    tp_size: int,
) -> tuple[tuple[BitRegion, ...], tuple[BitRegion, ...]]:
    """Regions for one TP shard of Megatron's GDN ``in_proj`` mapped to the
    head-grouped fused HF tensors (``in_proj_qkvz``, ``in_proj_ba``) of
    :class:`GDNLinearMapping`.

    Each HF tensor interleaves per key head: ``qkvz`` holds
    ``[q_head; k_head; v_group; z_group]`` and ``ba`` holds ``[b_group; a_group]``.
    """
    qk_dim = key_head_dim * num_key_heads
    v_dim = value_head_dim * num_value_heads
    qk_local = qk_dim // tp_size
    v_local = v_dim // tp_size
    nvh_local = num_value_heads // tp_size
    nqh_local = num_key_heads // tp_size
    v_per_group = num_value_heads // num_key_heads
    v_group_rows = v_per_group * value_head_dim
    head_rows = 2 * key_head_dim + 2 * v_group_rows
    hidden = hidden_size

    def qkvz_box(local_row: int, within_head: int, rows: int) -> BitRegion:
        return BitRegion(
            rank=rank,
            local_bit_offset=local_bit_offset + local_row * hidden,
            hf_bit_offset=(tp_rank * nqh_local * head_rows + within_head) * hidden,
            dims=(nqh_local, rows, hidden),
            local_strides=(rows * hidden, hidden, 1),
            hf_strides=(head_rows * hidden, hidden, 1),
        )

    qkvz = (
        qkvz_box(0, 0, key_head_dim),
        qkvz_box(qk_local, key_head_dim, key_head_dim),
        qkvz_box(2 * qk_local, 2 * key_head_dim, v_group_rows),
        qkvz_box(2 * qk_local + v_local, 2 * key_head_dim + v_group_rows, v_group_rows),
    )

    def ba_box(local_row: int, within_head: int) -> BitRegion:
        return BitRegion(
            rank=rank,
            local_bit_offset=local_bit_offset + local_row * hidden,
            hf_bit_offset=(
                tp_rank * nqh_local * 2 * v_per_group + within_head
            ) * hidden,
            dims=(nqh_local, v_per_group, hidden),
            local_strides=(v_per_group * hidden, hidden, 1),
            hf_strides=(2 * v_per_group * hidden, hidden, 1),
        )

    ba = (
        ba_box(2 * qk_local + 2 * v_local, 0),
        ba_box(2 * qk_local + 2 * v_local + nvh_local, v_per_group),
    )
    return qkvz, ba


def gdn_conv1d_regions(
    *,
    rank: int,
    local_bit_offset: int,
    key_head_dim: int,
    value_head_dim: int,
    num_key_heads: int,
    num_value_heads: int,
    tail_shape: Sequence[int],
    tp_rank: int,
    tp_size: int,
) -> tuple[BitRegion, ...]:
    """Regions for one TP shard of the GDN conv1d weight/bias (ChunkedMapping).

    Local rows are ``[q; k; v]`` for this TP rank; the HF tensor concatenates
    each component across TP ranks before ``[q; k; v]``.
    """
    qk_dim = key_head_dim * num_key_heads
    v_dim = value_head_dim * num_value_heads
    qk_local = qk_dim // tp_size
    v_local = v_dim // tp_size
    tail = tuple(int(d) for d in tail_shape)
    tail_numel = math.prod(tail) if tail else 1
    hf_strides = _contiguous_strides((2 * qk_dim + v_dim, *tail))

    def box(local_row: int, hf_row: int, rows: int) -> BitRegion:
        dims = (rows, *tail)
        return BitRegion(
            rank=rank,
            local_bit_offset=local_bit_offset + local_row * tail_numel,
            hf_bit_offset=hf_row * tail_numel,
            dims=dims,
            local_strides=_contiguous_strides(dims),
            hf_strides=hf_strides,
        )

    return (
        box(0, tp_rank * qk_local, qk_local),
        box(qk_local, qk_dim + tp_rank * qk_local, qk_local),
        box(2 * qk_local, 2 * qk_dim + tp_rank * v_local, v_local),
    )


def gated_mlp_regions(
    *,
    rank: int,
    local_bit_offset: int,
    gate_shape: Sequence[int],
    up_shape: Sequence[int],
    tp_rank: int,
    tp_size: int,
) -> tuple[tuple[BitRegion, ...], tuple[BitRegion, ...]]:
    """Regions for one TP shard of a fused ``[gate; up]`` FC1 parameter."""
    gate = tuple(gate_shape)
    up = tuple(up_shape)
    if gate != up or not gate:
        raise ValueError("gate and up shapes must be equal and non-empty")
    if gate[0] % tp_size != 0:
        raise ValueError(f"gate dim0 {gate[0]} not divisible by tp_size {tp_size}")
    if not (0 <= tp_rank < tp_size):
        raise ValueError(f"invalid tp_rank {tp_rank}")
    local_shape = (gate[0] // tp_size, *gate[1:])
    local_numel = math.prod(local_shape)
    hf_strides = _contiguous_strides(gate)
    local_strides = _contiguous_strides(local_shape)
    tail = math.prod(gate[1:]) if len(gate) > 1 else 1
    hf_base = tp_rank * local_shape[0] * tail
    gate_region = BitRegion(
        rank=rank,
        local_bit_offset=local_bit_offset,
        hf_bit_offset=hf_base,
        dims=local_shape,
        local_strides=local_strides,
        hf_strides=hf_strides,
    )
    up_region = BitRegion(
        rank=rank,
        local_bit_offset=local_bit_offset + local_numel,
        hf_bit_offset=hf_base,
        dims=local_shape,
        local_strides=local_strides,
        hf_strides=hf_strides,
    )
    return (gate_region,), (up_region,)


def fused_gated_expert_regions(
    *,
    rank: int,
    local_bit_offset: int,
    num_experts: int,
    intermediate_size: int,
    hidden_size: int,
    ep_rank: int,
    ep_size: int,
    etp_rank: int,
    etp_size: int,
    local_expert_id: int,
) -> tuple[BitRegion, ...]:
    """Regions for one local expert of a grouped ``[E, 2*O, I]`` HF tensor."""
    if num_experts % ep_size != 0 or not (0 <= ep_rank < ep_size):
        raise ValueError(f"invalid expert parallel layout E={num_experts}, EP={ep_size}")
    if intermediate_size % etp_size != 0 or not (0 <= etp_rank < etp_size):
        raise ValueError(
            f"invalid ETP layout O={intermediate_size}, ETP={etp_size}"
        )
    local_experts = num_experts // ep_size
    if not (0 <= local_expert_id < local_experts):
        raise ValueError(
            f"local_expert_id {local_expert_id} outside [0, {local_experts})"
        )
    global_expert_id = ep_rank * local_experts + local_expert_id
    rows_local = intermediate_size // etp_size
    expert_hf_stride = 2 * intermediate_size * hidden_size
    hf_expert_base = global_expert_id * expert_hf_stride
    row_offset = etp_rank * rows_local * hidden_size
    local_gate_offset = local_bit_offset
    local_up_offset = local_bit_offset + rows_local * hidden_size
    gate_region = BitRegion(
        rank=rank,
        local_bit_offset=local_gate_offset,
        hf_bit_offset=hf_expert_base + row_offset,
        dims=(rows_local, hidden_size),
        local_strides=(hidden_size, 1),
        hf_strides=(hidden_size, 1),
    )
    up_region = BitRegion(
        rank=rank,
        local_bit_offset=local_up_offset,
        hf_bit_offset=hf_expert_base + intermediate_size * hidden_size + row_offset,
        dims=(rows_local, hidden_size),
        local_strides=(hidden_size, 1),
        hf_strides=(hidden_size, 1),
    )
    return (gate_region, up_region)


def fused_expert_regions(
    *,
    rank: int,
    local_bit_offset: int,
    num_experts: int,
    expert_shape: Sequence[int],
    ep_rank: int,
    ep_size: int,
    etp_rank: int,
    etp_size: int,
    local_expert_id: int,
    shard_dim: int,
) -> tuple[BitRegion, ...]:
    """Regions for one local expert of a grouped ``[E, ...]`` HF tensor."""
    shape = tuple(expert_shape)
    if num_experts % ep_size != 0 or not (0 <= ep_rank < ep_size):
        raise ValueError(f"invalid expert parallel layout E={num_experts}, EP={ep_size}")
    if not (0 <= shard_dim < len(shape)):
        raise ValueError(f"invalid shard_dim {shard_dim}")
    if shape[shard_dim] % etp_size != 0 or not (0 <= etp_rank < etp_size):
        raise ValueError(
            f"invalid ETP layout shape={shape}, dim={shard_dim}, ETP={etp_size}"
        )
    local_experts = num_experts // ep_size
    if not (0 <= local_expert_id < local_experts):
        raise ValueError(
            f"local_expert_id {local_expert_id} outside [0, {local_experts})"
        )
    global_expert_id = ep_rank * local_experts + local_expert_id
    local_shape = list(shape)
    local_shape[shard_dim] //= etp_size
    local_shape_tuple = tuple(local_shape)
    expert_numel = math.prod(shape)
    tail = math.prod(shape[shard_dim + 1 :]) if shard_dim + 1 < len(shape) else 1
    hf_base = (
        global_expert_id * expert_numel
        + etp_rank * local_shape_tuple[shard_dim] * tail
    )
    return (
        BitRegion(
            rank=rank,
            local_bit_offset=local_bit_offset,
            hf_bit_offset=hf_base,
            dims=local_shape_tuple,
            local_strides=_contiguous_strides(local_shape_tuple),
            hf_strides=_contiguous_strides(shape),
        ),
    )


def truncated_vocab_regions(
    *,
    rank: int,
    local_bit_offset: int,
    org_vocab_size: int,
    hidden_size: int,
    tp_rank: int,
    tp_size: int,
    padded_vocab_size: int,
) -> tuple[BitRegion, ...]:
    """Vocab-parallel shard clipped to the real ``org_vocab_size`` rows.

    Local padding rows beyond the real vocabulary are excluded so they neither
    count as coverage nor contribute bitmap bits.
    """
    if padded_vocab_size % tp_size != 0:
        raise ValueError("padded_vocab_size must be divisible by tp_size")
    if not (0 <= tp_rank < tp_size):
        raise ValueError(f"invalid tp_rank {tp_rank}")
    shard_rows = padded_vocab_size // tp_size
    row_start = tp_rank * shard_rows
    valid_rows = max(0, min(shard_rows, org_vocab_size - row_start))
    if valid_rows == 0:
        return ()
    return (
        BitRegion(
            rank=rank,
            local_bit_offset=local_bit_offset,
            hf_bit_offset=row_start * hidden_size,
            dims=(valid_rows, hidden_size),
            local_strides=(hidden_size, 1),
            hf_strides=(hidden_size, 1),
        ),
    )


def _local_contiguous_chunks(region: BitRegion) -> Iterator[BitRegion]:
    """Yield sub-regions whose local layout is row-major contiguous."""
    dims: list[int] = []
    local_strides: list[int] = []
    hf_strides: list[int] = []
    for dim, ls, hs in zip(region.dims, region.local_strides, region.hf_strides):
        if dim == 0:
            return
        if dim == 1:
            continue
        dims.append(dim)
        local_strides.append(ls)
        hf_strides.append(hs)
    if not dims:
        if region.bit_length:
            yield BitRegion(
                rank=region.rank,
                local_bit_offset=region.local_bit_offset,
                hf_bit_offset=region.hf_bit_offset,
                dims=(1,),
                local_strides=(1,),
                hf_strides=(1,),
            )
        return
    contiguous = _contiguous_strides(dims)
    mismatch = next(
        (i for i, (have, want) in enumerate(zip(local_strides, contiguous)) if have != want),
        None,
    )
    if mismatch is None:
        yield BitRegion(
            rank=region.rank,
            local_bit_offset=region.local_bit_offset,
            hf_bit_offset=region.hf_bit_offset,
            dims=tuple(dims),
            local_strides=tuple(local_strides),
            hf_strides=tuple(hf_strides),
        )
        return
    split_dim = mismatch
    for index in range(dims[split_dim]):
        yield from _local_contiguous_chunks(
            BitRegion(
                rank=region.rank,
                local_bit_offset=region.local_bit_offset
                + index * local_strides[split_dim],
                hf_bit_offset=region.hf_bit_offset + index * hf_strides[split_dim],
                dims=tuple(d for i, d in enumerate(dims) if i != split_dim),
                local_strides=tuple(
                    s for i, s in enumerate(local_strides) if i != split_dim
                ),
                hf_strides=tuple(
                    s for i, s in enumerate(hf_strides) if i != split_dim
                ),
            )
        )


def _decompose_flat_range(
    shape: tuple[int, ...],
    hf_strides: tuple[int, ...],
    local_origin: int,
    hf_origin: int,
    start: int,
    length: int,
) -> Iterator[BitRegion]:
    """Decompose a flat range of a locally-contiguous region into boxes."""
    if length <= 0:
        return
    total = math.prod(shape)
    if start == 0 and length == total:
        yield BitRegion(
            rank=0,
            local_bit_offset=local_origin,
            hf_bit_offset=hf_origin,
            dims=shape,
            local_strides=_contiguous_strides(shape),
            hf_strides=hf_strides,
        )
        return
    if len(shape) == 1:
        yield BitRegion(
            rank=0,
            local_bit_offset=local_origin + start,
            hf_bit_offset=hf_origin + start * hf_strides[0],
            dims=(length,),
            local_strides=(1,),
            hf_strides=(hf_strides[0],),
        )
        return

    outer = shape[0]
    inner_shape = shape[1:]
    inner_strides = hf_strides[1:]
    inner_flat = math.prod(inner_shape)
    end = start + length

    first_outer, first_inner = divmod(start, inner_flat)
    remaining = length
    if first_inner != 0:
        take = min(inner_flat - first_inner, remaining)
        yield from _decompose_flat_range(
            inner_shape,
            inner_strides,
            local_origin + first_outer * inner_flat,
            hf_origin + first_outer * hf_strides[0],
            first_inner,
            take,
        )
        remaining -= take
        first_outer += 1
        if remaining == 0:
            return
    full_outer = remaining // inner_flat
    if full_outer > 0:
        yield BitRegion(
            rank=0,
            local_bit_offset=local_origin + first_outer * inner_flat,
            hf_bit_offset=hf_origin + first_outer * hf_strides[0],
            dims=(full_outer, *inner_shape),
            local_strides=_contiguous_strides((full_outer, *inner_shape)),
            hf_strides=(hf_strides[0], *inner_strides),
        )
        remaining -= full_outer * inner_flat
        first_outer += full_outer
    if remaining > 0:
        yield from _decompose_flat_range(
            inner_shape,
            inner_strides,
            local_origin + first_outer * inner_flat,
            hf_origin + first_outer * hf_strides[0],
            0,
            remaining,
        )


def restrict_regions_to_local_range(
    regions: Sequence[BitRegion],
    start_bit: int,
    end_bit: int,
    *,
    new_local_base: int = 0,
) -> tuple[BitRegion, ...]:
    """Slice regions to a contiguous local bit range.

    Used when a parameter's optimizer shard is split across DP ranks: each DP
    rank contributes the intersection of its local range with the full model
    shard geometry.  Local offsets in the result are relative to ``start_bit``
    and shifted by ``new_local_base``.
    """
    if start_bit < 0 or end_bit < start_bit:
        raise ContributionError(f"invalid local range [{start_bit}, {end_bit})")
    out: list[BitRegion] = []
    for region in regions:
        for rank_chunk in _local_contiguous_chunks(region):
            shape = rank_chunk.dims
            chunk_len = math.prod(shape)
            chunk_start = rank_chunk.local_bit_offset
            chunk_end = chunk_start + chunk_len
            lo = max(start_bit, chunk_start)
            hi = min(end_bit, chunk_end)
            if lo >= hi:
                continue
            for piece in _decompose_flat_range(
                shape,
                rank_chunk.hf_strides,
                chunk_start,
                rank_chunk.hf_bit_offset,
                lo - chunk_start,
                hi - lo,
            ):
                out.append(
                    BitRegion(
                        rank=region.rank,
                        local_bit_offset=new_local_base + (piece.local_bit_offset - start_bit),
                        hf_bit_offset=piece.hf_bit_offset,
                        dims=piece.dims,
                        local_strides=piece.local_strides,
                        hf_strides=piece.hf_strides,
                    )
                )
    return tuple(out)


def shift_local_offsets(regions: Sequence[BitRegion], delta: int) -> tuple[BitRegion, ...]:
    """Add ``delta`` to every region's local bitmap offset."""
    if delta == 0:
        return tuple(regions)
    return tuple(
        BitRegion(
            rank=region.rank,
            local_bit_offset=region.local_bit_offset + delta,
            hf_bit_offset=region.hf_bit_offset,
            dims=region.dims,
            local_strides=region.local_strides,
            hf_strides=region.hf_strides,
        )
        for region in regions
    )


def iter_local_contiguous_chunks(region: BitRegion) -> Iterator[BitRegion]:
    """Yield sub-regions whose local layout is contiguous row-major."""
    yield from _local_contiguous_chunks(region)


def compile_local_intervals(table: ContributionTable) -> tuple[LocalIntervals, ...]:
    """Precompile per-rank contiguous local bit spans from all regions."""
    per_rank: dict[int, list[tuple[int, int, int]]] = {}
    for spec in table.tensors:
        if not spec.countable:
            continue
        for region in table.regions_for(spec.tensor_id):
            for chunk in _local_contiguous_chunks(region):
                length = chunk.bit_length
                if length <= 0:
                    continue
                per_rank.setdefault(region.rank, []).append(
                    (chunk.local_bit_offset, length, spec.tensor_id)
                )
    result = []
    for rank in sorted(per_rank):
        entries = sorted(per_rank[rank])
        result.append(
            LocalIntervals(
                rank=rank,
                starts=torch.tensor([e[0] for e in entries], dtype=torch.int64),
                lengths=torch.tensor([e[1] for e in entries], dtype=torch.int64),
                tensor_ids=torch.tensor([e[2] for e in entries], dtype=torch.int64),
            )
        )
    return tuple(result)


def intervals_for_rank(
    table: ContributionTable, rank: int
) -> Optional[LocalIntervals]:
    intervals = table.local_intervals or compile_local_intervals(table)
    for entry in intervals:
        if entry.rank == rank:
            return entry
    return None


def split_local_contiguous_box(
    *,
    rank: int,
    local_bit_offset: int,
    hf_bit_offset: int,
    dims: tuple[int, ...],
    hf_strides: tuple[int, ...],
    start: int,
    length: int,
) -> tuple[BitRegion, ...]:
    """Slice a locally-contiguous box's flat local range into grid boxes."""
    pieces = []
    for piece in _decompose_flat_range(
        dims, hf_strides, local_bit_offset, hf_bit_offset, start, length
    ):
        pieces.append(
            BitRegion(
                rank=rank,
                local_bit_offset=piece.local_bit_offset,
                hf_bit_offset=piece.hf_bit_offset,
                dims=piece.dims,
                local_strides=piece.local_strides,
                hf_strides=piece.hf_strides,
            )
        )
    return tuple(pieces)
