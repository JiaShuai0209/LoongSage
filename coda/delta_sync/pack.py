"""Streaming pack of HF output tensors for delta weight sync.

The sender walks the Bridge export in its fixed order.  For every planned
DELTA output, ``StreamingBitmapSource`` advances the deterministic per-tensor
window plan and gathers the HF bitmap on the reorder/broadcast rank; only that
rank materializes the current tensor bitmap, packs the changed values and
releases the bitmap immediately.  Metadata-only plans (SKIP/FULL) do not touch
the window machinery.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import torch

from coda.delta_sync import bitmap
from coda.delta_sync.contribution import ContributionTable
from coda.delta_sync.plan import Plan, PlanMismatchError
from coda.delta_sync.reorder import (
    DEFAULT_TILE_BITS,
    DEFAULT_WINDOW_BYTES,
    WindowReorderSession,
    plan_tensor_windows,
)
from coda.delta_sync.types import TensorEncoding


class StreamingBitmapSink:
    """Production single-tensor streaming sink for reordered HF bitmaps.

    Only one tensor's HF mask is resident at a time.  The sink writes strided
    boxes through ``as_strided`` and packs/releases the bitmap when the tensor
    is complete; it never keeps a whole-model bitmap.
    """

    def __init__(
        self, table: ContributionTable, device: Optional[torch.device] = None
    ) -> None:
        self.table = table
        self.device = device or torch.device("cpu")
        self._active_tensor_id: Optional[int] = None
        self._mask: Optional[torch.Tensor] = None
        self._written_bits = 0
        self.peak_resident_bitmap_bits = 0

    @property
    def active_tensor_id(self) -> Optional[int]:
        return self._active_tensor_id

    def begin_tensor(self, tensor_id: int) -> None:
        if self._active_tensor_id is not None:
            raise RuntimeError(
                f"tensor {self._active_tensor_id} bitmap still active; "
                f"cannot begin tensor {tensor_id}"
            )
        spec = self.table.tensor(tensor_id)
        self._active_tensor_id = tensor_id
        self._mask = torch.zeros(
            spec.numel, dtype=torch.bool, device=self.device
        )
        self._written_bits = 0
        self.peak_resident_bitmap_bits = max(
            self.peak_resident_bitmap_bits, spec.numel
        )

    def write_box(
        self,
        tensor_id: int,
        hf_bit_offset: int,
        dims: tuple[int, ...],
        hf_strides: tuple[int, ...],
        values: torch.Tensor,
    ) -> None:
        if tensor_id != self._active_tensor_id or self._mask is None:
            raise RuntimeError(
                f"write_box for tensor {tensor_id} while active tensor is "
                f"{self._active_tensor_id}"
            )
        spec = self.table.tensor(tensor_id)
        bit_length = 1
        for dim in dims:
            bit_length *= dim
        if values.numel() != bit_length:
            raise ValueError(
                f"box has {bit_length} bits, got {values.numel()} values"
            )
        if bit_length == 0:
            return
        max_offset = hf_bit_offset + sum(
            (dim - 1) * stride for dim, stride in zip(dims, hf_strides)
        )
        if hf_bit_offset < 0 or max_offset >= spec.numel:
            raise ValueError(
                f"box range [{hf_bit_offset}, {max_offset}] outside tensor "
                f"{spec.hf_name!r} of {spec.numel} elements"
            )
        view = torch.as_strided(
            self._mask,
            size=tuple(dims),
            stride=tuple(hf_strides),
            storage_offset=hf_bit_offset,
        )
        view.copy_(
            values.to(device=self._mask.device, dtype=torch.bool).reshape(
                tuple(dims)
            )
        )
        self._written_bits += bit_length

    def take_packed(self, tensor_id: int) -> torch.Tensor:
        if tensor_id != self._active_tensor_id or self._mask is None:
            raise RuntimeError(
                f"take_packed for tensor {tensor_id} while active tensor is "
                f"{self._active_tensor_id}"
            )
        spec = self.table.tensor(tensor_id)
        if self._written_bits != spec.numel:
            raise RuntimeError(
                f"tensor {tensor_id} bitmap incomplete: wrote "
                f"{self._written_bits} of {spec.numel} bits"
            )
        packed = bitmap.pack_bools(self._mask)
        self._active_tensor_id = None
        self._mask = None
        self._written_bits = 0
        return packed


class StreamingBitmapSource:
    """Advance per-output window reorder as the export walks tensors in order.

    ``bitmap_for`` can only move forward through the plan's DELTA outputs.
    Every rank consumes the same per-tensor windows in the same order; only
    ``reorder_rank`` receives and returns the packed HF bitmap, all other ranks
    participate in the collectives and return ``None``.
    """

    def __init__(
        self,
        table: ContributionTable,
        plan: Plan,
        local_bitmap: torch.Tensor,
        *,
        rank: int,
        world_size: int = 1,
        reorder_rank: int = 0,
        group=None,
        window_bytes: int = DEFAULT_WINDOW_BYTES,
        tile_bits: int = DEFAULT_TILE_BITS,
        device: Optional[torch.device] = None,
    ) -> None:
        if window_bytes <= 0:
            raise ValueError("window_bytes must be positive")
        if len(plan.encodings) != table.tensor_count:
            raise ValueError("plan tensor count does not match table")
        self.table = table
        self.plan = plan
        self.rank = rank
        self.reorder_rank = reorder_rank
        self.window_bytes = window_bytes
        self._delta_ids = [
            spec.tensor_id
            for spec in table.tensors
            if spec.countable
            and plan.encoding_for(spec.tensor_id) is TensorEncoding.DELTA
        ]
        self._sink = (
            StreamingBitmapSink(table, device=device or local_bitmap.device)
            if rank == reorder_rank
            else None
        )
        self._session = WindowReorderSession(
            local_bitmap=local_bitmap,
            rank=rank,
            world_size=world_size,
            reorder_rank=reorder_rank,
            group=group,
            sink=self._sink,
            tile_bits=tile_bits,
            device=device,
        )
        self._next_index = 0
        self._finished = False
        self._finish_result = None
        self.peak_resident_bitmap_bits = 0
        self.max_tensor_bitmap_bits = 0
        self.max_window_payload_bits = 0

    @property
    def is_reorder_rank(self) -> bool:
        return self.rank == self.reorder_rank

    @property
    def delta_tensor_ids(self) -> tuple[int, ...]:
        return tuple(self._delta_ids)

    def bitmap_for(self, tensor_id: int) -> Optional[torch.Tensor]:
        if self._finished:
            raise RuntimeError("StreamingBitmapSource is already finished")
        if self._next_index >= len(self._delta_ids):
            raise ValueError(
                f"no more planned DELTA outputs; unexpected tensor {tensor_id}"
            )
        expected_id = self._delta_ids[self._next_index]
        if tensor_id != expected_id:
            raise ValueError(
                f"DELTA outputs must be requested in deterministic order: "
                f"expected tensor {expected_id}, got {tensor_id}"
            )
        spec = self.table.tensor(tensor_id)
        self.max_tensor_bitmap_bits = max(
            self.max_tensor_bitmap_bits, spec.numel
        )
        if self._sink is not None:
            self._sink.begin_tensor(tensor_id)
        for window in plan_tensor_windows(
            self.table,
            self.plan,
            tensor_id,
            window_bytes=self.window_bytes,
        ):
            window_bits = window.payload_bytes() * 8
            self.max_window_payload_bits = max(
                self.max_window_payload_bits, window_bits
            )
            if self._sink is not None:
                self.peak_resident_bitmap_bits = max(
                    self.peak_resident_bitmap_bits, spec.numel + window_bits
                )
            self._session.process_window(window)
        self._next_index += 1
        if self._sink is None:
            return None
        return self._sink.take_packed(tensor_id)

    def finish(self):
        """Finish all windows and return the reorder stats on reorder rank."""
        if self._finished:
            return self._finish_result
        if self._next_index != len(self._delta_ids):
            remaining = self._delta_ids[self._next_index :]
            raise RuntimeError(
                f"StreamingBitmapSource finished before consuming all DELTA "
                f"outputs: remaining tensor ids {remaining}"
            )
        self._finished = True
        self._finish_result = self._session.finish()
        return self._finish_result


@dataclass
class PackStats:
    skip_tensors: int = 0
    full_tensors: int = 0
    delta_tensors: int = 0
    full_bytes: int = 0
    delta_bitmap_bytes: int = 0
    delta_value_bytes: int = 0

    @property
    def delta_payload_bytes(self) -> int:
        return self.delta_bitmap_bytes + self.delta_value_bytes

    @property
    def total_payload_bytes(self) -> int:
        return self.full_bytes + self.delta_payload_bytes


class StreamingWeightPacker:
    """Pack full/delta tensors while advancing streaming reorder on all ranks.

    The ``sender`` must implement ``broadcast_round_control(control)``,
    ``send_full(tensor_id=..., name=..., tensor=...)``,
    ``send_delta(tensor_id=..., name=..., tensor=..., packed_bitmap=...,
    values=...)`` and ``send_end()`` (``TransferMeshChannel`` provides these in
    the protocol layer; tests may pass a small fake).
    """

    def __init__(
        self,
        table: ContributionTable,
        plan: Plan,
        source: StreamingBitmapSource,
        sender,
        *,
        broadcast_source: bool,
        control=None,
    ) -> None:
        if broadcast_source and not source.is_reorder_rank:
            raise ValueError(
                "broadcast source must be the reorder rank that receives bitmaps"
            )
        self.table = table
        self.plan = plan
        self.source = source
        self.sender = sender
        self.broadcast_source = broadcast_source
        self.control = control
        self._name_to_id = {spec.hf_name: spec.tensor_id for spec in table.tensors}

    def run(self, exported_weights: Iterable[tuple[str, torch.Tensor]]) -> PackStats:
        stats = PackStats()
        if self.control is not None:
            self.sender.broadcast_round_control(self.control)
        seen: set[int] = set()
        for name, tensor in exported_weights:
            tensor_id = self._name_to_id.get(name)
            if tensor_id is None:
                raise ValueError(f"exported tensor {name!r} is not in the table")
            if tensor_id in seen:
                raise ValueError(f"duplicate exported tensor {name!r}")
            seen.add(tensor_id)
            spec = self.table.tensor(tensor_id)
            if tuple(tensor.shape) != spec.shape:
                raise ValueError(
                    f"exported tensor {name!r} shape {tuple(tensor.shape)} != "
                    f"table shape {spec.shape}"
                )
            encoding = self.plan.encoding_for(tensor_id)
            if encoding is TensorEncoding.SKIP:
                stats.skip_tensors += 1
                continue
            if encoding is TensorEncoding.FULL:
                stats.full_tensors += 1
                stats.full_bytes += tensor.numel() * tensor.element_size()
                if self.broadcast_source:
                    self.sender.send_full(
                        tensor_id=tensor_id, name=name, tensor=tensor
                    )
                continue
            if encoding is not TensorEncoding.DELTA:
                raise PlanMismatchError(
                    f"unsupported plan encoding {encoding!r} for tensor {tensor_id}"
                )
            packed_bitmap = self.source.bitmap_for(tensor_id)
            if not self.broadcast_source:
                continue
            if packed_bitmap is None:
                raise RuntimeError(
                    "broadcast source did not receive a bitmap from reorder"
                )
            expected_bytes = bitmap.packed_bytes(spec.numel)
            if packed_bitmap.dtype != torch.uint8 or packed_bitmap.numel() != expected_bytes:
                raise PlanMismatchError(
                    f"tensor {tensor_id} bitmap has {packed_bitmap.numel()} bytes "
                    f"of dtype {packed_bitmap.dtype}, expected {expected_bytes} uint8 bytes"
                )
            if not bitmap.tail_is_zero(packed_bitmap, spec.numel):
                raise PlanMismatchError(
                    f"tensor {tensor_id} bitmap has non-zero tail padding bits"
                )
            observed = bitmap.popcount(packed_bitmap, spec.numel)
            expected = self.plan.changed_counts[tensor_id]
            if observed != expected:
                raise PlanMismatchError(
                    f"tensor {tensor_id} Pass 2 popcount {observed} != plan {expected}"
                )
            mask = bitmap.unpack_bools(packed_bitmap, spec.numel)
            flat = tensor.reshape(-1)
            values = flat[mask].contiguous()
            if values.numel() != observed:
                raise PlanMismatchError(
                    f"tensor {tensor_id} selected {values.numel()} values for "
                    f"{observed} changed bits"
                )
            stats.delta_tensors += 1
            stats.delta_bitmap_bytes += packed_bitmap.numel()
            stats.delta_value_bytes += values.numel() * values.element_size()
            self.sender.send_delta(
                tensor_id=tensor_id,
                name=name,
                tensor=tensor,
                packed_bitmap=packed_bitmap,
                values=values,
            )
            del mask, values, packed_bitmap
        self.source.finish()
        if self.broadcast_source:
            self.sender.send_end()
        return stats
