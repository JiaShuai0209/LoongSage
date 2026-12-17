"""Streaming pack of HF output tensors for delta weight sync.

The sender walks the Bridge export in its fixed order.  For every planned
DELTA output, ``StreamingBitmapSource`` advances the deterministic per-tensor
window plan and gathers the HF bitmap on the reorder/broadcast rank; only that
rank materializes the current tensor bitmap, packs the changed values and
releases the bitmap immediately.  Metadata-only plans (SKIP/FULL) do not touch
the window machinery.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import torch.distributed as dist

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
from coda.transfer_mesh.protocol import (
    ManifestEntry,
    ProtocolError,
    RoundControl,
    SyncMode,
    manifest_digest,
    validate_manifest_entries,
)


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
        self.peak_resident_bitmap_bytes = 0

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
        self.peak_resident_bitmap_bytes = max(
            self.peak_resident_bitmap_bytes, spec.numel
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
        self.world_size = world_size
        self.group = group
        self.window_bytes = window_bytes
        self.tile_bits = tile_bits
        self._decision = None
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
        self.peak_resident_bitmap_bytes = 0
        self.max_tensor_bitmap_bytes = 0

    @property
    def is_reorder_rank(self) -> bool:
        return self.rank == self.reorder_rank

    def bind_decision(self, decision: "RoundDecision") -> None:
        """Bind the collectively agreed round decision to this source."""
        if self._decision is not None and self._decision != decision:
            raise ProtocolError("source already bound to a different round decision")
        expected_encodings = tuple(
            int(self.plan.encoding_for(spec.tensor_id).value)
            for spec in self.table.tensors
        )
        if decision.plan_encodings != expected_encodings:
            raise ProtocolError("source plan differs from round decision")
        if (
            decision.rank != self.rank
            or decision.reorder_rank != self.reorder_rank
            or decision.window_bytes != self.window_bytes
            or decision.tile_bits != self.tile_bits
        ):
            raise ProtocolError("source parameters differ from round decision")
        self._decision = decision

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
        self.max_tensor_bitmap_bytes = max(
            self.max_tensor_bitmap_bytes, spec.numel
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
                self.peak_resident_bitmap_bytes = max(
                    self.peak_resident_bitmap_bytes,
                    spec.numel + window.payload_bytes(),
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


def _select_changed_values(
    tensor: torch.Tensor,
    packed_bitmap: torch.Tensor,
    bit_length: int,
    *,
    tile_bits: int = 1 << 20,
) -> torch.Tensor:
    """Select ``tensor.flatten()[mask]`` tile by tile with bounded temp memory."""
    flat = tensor.reshape(-1)
    parts: list[torch.Tensor] = []
    position = 0
    while position < bit_length:
        chunk = min(tile_bits, bit_length - position)
        tile = bitmap.extract_bits(packed_bitmap, position, chunk)
        mask = bitmap.unpack_bools(tile, chunk)
        if mask.device != flat.device:
            mask = mask.to(flat.device)
        selected = flat[position : position + chunk][mask]
        if selected.numel():
            parts.append(selected)
        position += chunk
    if not parts:
        return flat[:0].clone()
    return torch.cat(parts).contiguous()


def _table_manifest_entries(table: ContributionTable) -> tuple[ManifestEntry, ...]:
    entries = tuple(
        ManifestEntry(
            tensor_id=spec.tensor_id,
            hf_name=spec.hf_name,
            shape=tuple(spec.shape),
            dtype=str(spec.dtype),
        )
        for spec in table.tensors
    )
    validate_manifest_entries(entries)
    return entries


def table_manifest_digest(table: ContributionTable) -> str:
    return manifest_digest(_table_manifest_entries(table))


def _control_fingerprint(control: RoundControl) -> str:
    payload = (
        control.sync_mode.value,
        control.protocol_version,
        bool(control.delta_enabled),
        control.table_epoch,
        control.attempt_id,
        control.base_version,
        control.target_version,
        control.group_epoch,
        control.manifest_digest,
        bytes(control.plan),
        control.tensor_count,
        tuple(
            (entry.tensor_id, entry.hf_name, tuple(entry.shape), entry.dtype)
            for entry in control.manifest
        ),
    )
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RoundDecision:
    """Canonical per-rank decision compared across the training group."""

    rank: int
    reorder_rank: int
    broadcast_source: bool
    window_bytes: int
    tile_bits: int
    table_tensor_count: int
    table_digest: str
    plan_encodings: tuple[int, ...]
    changed_counts: tuple[int, ...]
    plan_table_epoch: int
    plan_attempt_id: int
    plan_base_version: int
    table_epoch: int
    attempt_id: int
    base_version: int
    target_version: int
    group_epoch: int
    control_present: bool
    control_digest: str

    def canonical(self) -> tuple:
        return (
            self.reorder_rank,
            self.window_bytes,
            self.tile_bits,
            self.table_tensor_count,
            self.table_digest,
            self.plan_encodings,
            self.changed_counts,
            self.plan_table_epoch,
            self.plan_attempt_id,
            self.plan_base_version,
            self.table_epoch,
            self.attempt_id,
            self.base_version,
            self.target_version,
            self.group_epoch,
            self.control_present,
            self.control_digest,
        )


def build_round_decision(
    table: ContributionTable,
    plan: Plan,
    *,
    rank: int,
    reorder_rank: int,
    broadcast_source: bool,
    window_bytes: int,
    tile_bits: int,
    control: Optional[RoundControl] = None,
) -> RoundDecision:
    entries = _table_manifest_entries(table)
    if control is not None:
        table_epoch = control.table_epoch
        attempt_id = control.attempt_id
        base_version = control.base_version
        target_version = control.target_version
        group_epoch = control.group_epoch
        control_present = True
        control_digest = _control_fingerprint(control)
    else:
        table_epoch = plan.table_epoch
        attempt_id = plan.attempt_id
        base_version = plan.base_version
        target_version = 0
        group_epoch = 0
        control_present = False
        control_digest = ""
    return RoundDecision(
        rank=rank,
        reorder_rank=reorder_rank,
        broadcast_source=bool(broadcast_source),
        window_bytes=window_bytes,
        tile_bits=tile_bits,
        table_tensor_count=table.tensor_count,
        table_digest=manifest_digest(entries),
        plan_encodings=tuple(
            int(plan.encoding_for(spec.tensor_id).value)
            for spec in table.tensors
        ),
        changed_counts=tuple(int(c) for c in plan.changed_counts),
        plan_table_epoch=plan.table_epoch,
        plan_attempt_id=plan.attempt_id,
        plan_base_version=plan.base_version,
        table_epoch=table_epoch,
        attempt_id=attempt_id,
        base_version=base_version,
        target_version=target_version,
        group_epoch=group_epoch,
        control_present=control_present,
        control_digest=control_digest,
    )


def agree_round_decision(
    decision: RoundDecision,
    *,
    group=None,
    world_size: int,
) -> RoundDecision:
    """Collectively compare the decision on every training rank before data.

    Any mismatch or non-unique broadcast source fails on all ranks before a
    control frame or data window is sent.
    """
    if world_size <= 1:
        if not decision.broadcast_source or decision.rank != decision.reorder_rank:
            raise ProtocolError(
                "single-rank round must have the reorder rank as broadcast source"
            )
        return decision
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError(
            "distributed round decision agreement requires initialized dist"
        )
    gathered = [None] * world_size
    dist.all_gather_object(gathered, decision, group=group)
    if any(item is None for item in gathered):
        raise ProtocolError("round decision agreement missing rank")
    base = gathered[0].canonical()
    for item in gathered[1:]:
        if item.canonical() != base:
            raise ProtocolError(
                "round decision mismatch across training ranks "
                f"(rank {decision.rank} disagreed on plan, window, control or "
                "round identity)"
            )
    sources = [item for item in gathered if item.broadcast_source]
    if len(sources) != 1:
        raise ProtocolError(
            f"round must have exactly one broadcast source, got "
            f"{len(sources)}"
        )
    if sources[0].rank != sources[0].reorder_rank:
        raise ProtocolError(
            "broadcast source rank must equal reorder rank "
            f"({sources[0].rank} != {sources[0].reorder_rank})"
        )
    return gathered[decision.rank] if decision.rank < len(gathered) else decision


def validate_local_round_decision(
    decision: RoundDecision,
    *,
    table: ContributionTable,
    plan: Plan,
    source: StreamingBitmapSource,
    control: Optional[RoundControl],
) -> None:
    entries = _table_manifest_entries(table)
    if decision.table_tensor_count != len(entries):
        raise ProtocolError("round decision tensor count mismatch")
    if decision.table_digest != manifest_digest(entries):
        raise ProtocolError("round decision table digest mismatch")
    expected_encodings = tuple(
        int(plan.encoding_for(spec.tensor_id).value) for spec in table.tensors
    )
    if decision.plan_encodings != expected_encodings:
        raise ProtocolError("round decision plan encodings mismatch")
    if decision.changed_counts != tuple(int(c) for c in plan.changed_counts):
        raise ProtocolError("round decision changed counts mismatch")
    if decision.plan_table_epoch != plan.table_epoch:
        raise ProtocolError("round decision plan table_epoch mismatch")
    if decision.plan_attempt_id != plan.attempt_id:
        raise ProtocolError("round decision plan attempt_id mismatch")
    if decision.plan_base_version != plan.base_version:
        raise ProtocolError("round decision plan base_version mismatch")
    if (
        decision.rank != source.rank
        or decision.reorder_rank != source.reorder_rank
        or decision.window_bytes != source.window_bytes
        or decision.tile_bits != source.tile_bits
    ):
        raise ProtocolError("round decision source parameters mismatch")
    if decision.broadcast_source != source.is_reorder_rank:
        raise ProtocolError(
            "broadcast source must be the reorder rank"
        )
    if control is None:
        if decision.control_present:
            raise ProtocolError("control frame present on only some ranks")
        return
    if not decision.control_present:
        raise ProtocolError("control frame missing on this rank")
    if decision.control_digest != _control_fingerprint(control):
        raise ProtocolError("round decision control fingerprint mismatch")
    if control.sync_mode is not SyncMode.DELTA:
        raise ProtocolError("streaming pack requires a DELTA control frame")
    if not control.delta_enabled:
        raise ProtocolError("streaming pack requires delta_enabled=True")
    if control.table_epoch != plan.table_epoch:
        raise ProtocolError("control table_epoch != plan table_epoch")
    if control.attempt_id != plan.attempt_id:
        raise ProtocolError("control attempt_id != plan attempt_id")
    if control.base_version != plan.base_version:
        raise ProtocolError("control base_version != plan base_version")
    if tuple(int(e.value) for e in control.plan_encodings()) != expected_encodings:
        raise ProtocolError("control plan bytes differ from local plan")
    if control.tensor_count != len(entries):
        raise ProtocolError("control tensor_count differs from table")
    if control.manifest_digest != manifest_digest(entries):
        raise ProtocolError(
            "control manifest_digest differs from table manifest digest"
        )
    if control.manifest:
        validate_manifest_entries(control.manifest)
        if tuple(control.manifest) != entries:
            raise ProtocolError("control manifest differs from table manifest")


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

    Before any control frame or data window, all training ranks compare one
    canonical :class:`RoundDecision` (plan, window/tile, round identity,
    manifest digest, control fingerprint and unique broadcast-source mapping).
    The source and packer then share that admitted decision.  The export stream
    must match the complete table manifest in order with exact dtype, and a
    successful end frame is only sent after complete consumption.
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
        self.table = table
        self.plan = plan
        self.source = source
        self.sender = sender
        self.broadcast_source = broadcast_source
        self.control = control
        self.decision: Optional[RoundDecision] = None
        self._name_to_id = {spec.hf_name: spec.tensor_id for spec in table.tensors}

    def _admit_round(self) -> RoundDecision:
        local_decision = build_round_decision(
            self.table,
            self.plan,
            rank=self.source.rank,
            reorder_rank=self.source.reorder_rank,
            broadcast_source=self.broadcast_source,
            window_bytes=self.source.window_bytes,
            tile_bits=self.source.tile_bits,
            control=self.control,
        )
        agreed = agree_round_decision(
            local_decision,
            group=self.source.group,
            world_size=self.source.world_size,
        )
        validate_local_round_decision(
            agreed,
            table=self.table,
            plan=self.plan,
            source=self.source,
            control=self.control,
        )
        self.source.bind_decision(agreed)
        self.decision = agreed
        return agreed

    def run(self, exported_weights: Iterable[tuple[str, torch.Tensor]]) -> PackStats:
        self._admit_round()
        stats = PackStats()
        round_started = False
        try:
            if self.control is not None:
                self.sender.broadcast_round_control(self.control)
                round_started = True
            specs = list(self.table.tensors)
            position = 0
            for name, tensor in exported_weights:
                if position >= len(specs):
                    raise PlanMismatchError(
                        f"export yielded extra tensor {name!r} after the "
                        f"{len(specs)}-entry manifest"
                    )
                spec = specs[position]
                if name != spec.hf_name:
                    raise PlanMismatchError(
                        f"export order mismatch at position {position}: "
                        f"expected {spec.hf_name!r}, got {name!r}"
                    )
                if tuple(tensor.shape) != spec.shape:
                    raise PlanMismatchError(
                        f"exported tensor {name!r} shape {tuple(tensor.shape)} != "
                        f"table shape {spec.shape}"
                    )
                if tensor.dtype != spec.dtype:
                    raise PlanMismatchError(
                        f"exported tensor {name!r} dtype {tensor.dtype} != "
                        f"table dtype {spec.dtype}"
                    )
                tensor_id = spec.tensor_id
                encoding = self.plan.encoding_for(tensor_id)
                position += 1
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
                if (
                    packed_bitmap.dtype != torch.uint8
                    or packed_bitmap.numel() != expected_bytes
                ):
                    raise PlanMismatchError(
                        f"tensor {tensor_id} bitmap has {packed_bitmap.numel()} bytes "
                        f"of dtype {packed_bitmap.dtype}, expected {expected_bytes} uint8 bytes"
                    )
                if not bitmap.tail_is_zero(packed_bitmap, spec.numel):
                    raise PlanMismatchError(
                        f"tensor {tensor_id} bitmap has non-zero tail padding bits"
                    )
                starts = torch.tensor(
                    [0], dtype=torch.int64, device=packed_bitmap.device
                )
                lengths = torch.tensor(
                    [spec.numel], dtype=torch.int64, device=packed_bitmap.device
                )
                observed = int(
                    bitmap.popcount_ranges(
                        packed_bitmap, starts, lengths
                    )[0].item()
                )
                expected = self.plan.changed_counts[tensor_id]
                if observed != expected:
                    raise PlanMismatchError(
                        f"tensor {tensor_id} Pass 2 popcount {observed} != plan {expected}"
                    )
                values = _select_changed_values(
                    tensor, packed_bitmap, spec.numel
                )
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
                del values, packed_bitmap
            if position != len(specs):
                missing = [spec.hf_name for spec in specs[position:]]
                raise PlanMismatchError(
                    f"export ended after {position} of {len(specs)} tensors; "
                    f"missing {missing}"
                )
            self.source.finish()
            if self.broadcast_source:
                self.sender.send_end()
            return stats
        except Exception as exc:
            if (
                round_started
                and self.broadcast_source
                and hasattr(self.sender, "send_abort")
            ):
                try:
                    self.sender.send_abort(f"{type(exc).__name__}: {exc}")
                except Exception:
                    pass
            raise
