"""TransferMesh protocol definitions.

Defines TensorSpec, MetaFrame and round control frames for metadata
transmission, including delta-sync encodings and version fields.
"""

from __future__ import annotations

import hashlib
import math
import pickle
import struct
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import torch

from coda.delta_sync.types import TensorEncoding

PROTOCOL_VERSION = 2
LEGACY_PROTOCOL_VERSION = 1


class ProtocolError(ValueError):
    """Protocol validation failure (incompatible version, digest, epoch...)."""


class ProtocolVersionError(ProtocolError):
    """Peer protocol version cannot carry the requested sync mode."""


class StaleAttemptError(ProtocolError):
    """Frame or control belongs to an expired update attempt."""


class SyncMode(str, Enum):
    FULL = "full"
    DELTA = "delta"


class TransferMode(str, Enum):
    """Transport/bucket mode: A legacy baseline, B full optimization, C delta."""

    A = "A"
    B = "B"
    C = "C"


def supports_delta(protocol_version: int) -> bool:
    return int(protocol_version) >= PROTOCOL_VERSION


def _coerce_sync_mode(value) -> SyncMode:
    if isinstance(value, SyncMode):
        return value
    try:
        return SyncMode(str(value))
    except ValueError as exc:
        raise ProtocolError(f"unknown sync_mode {value!r}") from exc


@dataclass(frozen=True)
class ManifestEntry:
    tensor_id: int
    hf_name: str
    shape: tuple[int, ...]
    dtype: str


def manifest_digest(entries) -> str:
    """Deterministic digest of the ordered output manifest."""
    digest = hashlib.sha256()
    normalized = [
        ManifestEntry(int(e.tensor_id), str(e.hf_name), tuple(int(d) for d in e.shape), str(e.dtype))
        for e in entries
    ]
    for entry in normalized:
        name = entry.hf_name.encode("utf-8")
        dtype = entry.dtype.encode("utf-8")
        digest.update(struct.pack("<II", entry.tensor_id, len(name)))
        digest.update(name)
        digest.update(struct.pack("<I", len(entry.shape)))
        for dim in entry.shape:
            digest.update(struct.pack("<q", dim))
        digest.update(struct.pack("<I", len(dtype)))
        digest.update(dtype)
    return digest.hexdigest()


@dataclass
class RoundControl:
    """Control frame broadcast on the all-rank Gloo group before the first bucket.

    FULL rounds carry the output manifest and its digest; DELTA rounds carry
    the immutable plan ``uint8[L]`` bytes and round identifiers.  Both carry
    the manifest digest so the receiver can check its recorded table.
    """

    sync_mode: SyncMode = SyncMode.FULL
    protocol_version: int = PROTOCOL_VERSION
    delta_enabled: bool = True
    table_epoch: int = 0
    attempt_id: int = 0
    base_version: int = 0
    target_version: int = 0
    group_epoch: int = 0
    manifest: list[ManifestEntry] = field(default_factory=list)
    manifest_digest: str = ""
    plan: bytes = b""
    tensor_count: int = 0
    receiver_rules_digest: str = ""

    def __post_init__(self) -> None:
        self.sync_mode = _coerce_sync_mode(self.sync_mode)
        if not isinstance(self.manifest, list):
            self.manifest = list(self.manifest)
        if isinstance(self.plan, (bytearray, memoryview)):
            self.plan = bytes(self.plan)
        if self.sync_mode is SyncMode.DELTA:
            if not self.delta_enabled:
                raise ProtocolError("DELTA control frame requires delta_enabled=True")
            if not supports_delta(self.protocol_version):
                raise ProtocolVersionError(
                    f"protocol_version {self.protocol_version} cannot carry DELTA plans"
                )
            if self.tensor_count < 0:
                raise ProtocolError("negative tensor_count")
            if self.plan:
                if self.tensor_count and len(self.plan) != self.tensor_count:
                    raise ProtocolError(
                        f"plan length {len(self.plan)} != tensor_count {self.tensor_count}"
                    )
                if not self.tensor_count:
                    self.tensor_count = len(self.plan)
                for value in self.plan:
                    if int(value) > int(TensorEncoding.FULL.value):
                        raise ProtocolError(f"invalid plan encoding value {value}")
            elif self.tensor_count:
                raise ProtocolError("DELTA control is missing plan bytes")
        elif self.manifest:
            if self.tensor_count and self.tensor_count != len(self.manifest):
                raise ProtocolError(
                    f"manifest length {len(self.manifest)} != tensor_count "
                    f"{self.tensor_count}"
                )
            if not self.tensor_count:
                self.tensor_count = len(self.manifest)

    def plan_encodings(self) -> tuple[TensorEncoding, ...]:
        if not self.plan:
            return ()
        return tuple(TensorEncoding(int(value)) for value in self.plan)

    def serialize(self) -> bytes:
        return pickle.dumps(self)

    @classmethod
    def deserialize(cls, data: bytes) -> "RoundControl":
        result = pickle.loads(data)
        if not isinstance(result, RoundControl):
            raise TypeError(
                f"Deserialized object is not a RoundControl: got {type(result)!r}"
            )
        result.sync_mode = _coerce_sync_mode(result.sync_mode)
        return result


@dataclass
class RolloutRankReport:
    """Per inference-rank report exchanged on the channel Gloo group (C1)."""

    rank: int
    attempt_id: int
    target_version: int
    success: bool = True
    error: str = ""
    sync_mode: str = ""
    receiver_rules: Optional[dict] = None
    direct_stats: dict = field(default_factory=dict)
    peak_memory_bytes: int = 0
    audit_result: Optional[dict] = None

    def to_dict(self) -> dict:
        return {
            "rank": int(self.rank),
            "attempt_id": int(self.attempt_id),
            "target_version": int(self.target_version),
            "success": bool(self.success),
            "error": str(self.error),
            "sync_mode": str(self.sync_mode),
            "receiver_rules": self.receiver_rules,
            "direct_stats": dict(self.direct_stats),
            "peak_memory_bytes": int(self.peak_memory_bytes),
            "audit_result": self.audit_result,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RolloutRankReport":
        return cls(
            rank=int(data["rank"]),
            attempt_id=int(data["attempt_id"]),
            target_version=int(data["target_version"]),
            success=bool(data.get("success", True)),
            error=str(data.get("error", "")),
            sync_mode=str(data.get("sync_mode", "")),
            receiver_rules=data.get("receiver_rules"),
            direct_stats=dict(data.get("direct_stats", {})),
            peak_memory_bytes=int(data.get("peak_memory_bytes", 0)),
            audit_result=data.get("audit_result"),
        )


@dataclass
class TensorSpec:
    """Describes single tensor location in physical buffer.

    Attributes:
        name: Tensor name (e.g., "model.layers.0.self_attn.q_proj.weight")
        shape: Original tensor shape
        offset: Start offset in flattened payload (in bytes); for DELTA this
            is the bitmap start (same as ``bitmap_offset``)
        dtype: Original tensor dtype string (e.g., "torch.bfloat16")
        tensor_id: Final HF output tensor id (``None`` for legacy specs)
        encoding: TensorEncoding SKIP/DELTA/FULL
        bit_length: HF bitmap bit length (number of elements in the output)
        value_count: number of values carried (DELTA ``k``; FULL ``numel``)
        bitmap_offset: byte offset of packed bitmap within the bucket
        value_offset: byte offset of values within the bucket
    """
    name: str
    shape: tuple[int, ...]
    offset: int
    dtype: str = ""
    tensor_id: int | None = None
    encoding: TensorEncoding = TensorEncoding.FULL
    bit_length: int = 0
    value_count: int = 0
    bitmap_offset: int = 0
    value_offset: int = 0

    def numel(self) -> int:
        """Return the number of elements in this tensor."""
        return math.prod(self.shape)

    def __setstate__(self, state):
        self.__dict__.update(state)
        numel = math.prod(tuple(state.get("shape", ())))
        offset = int(state.get("offset", 0))
        defaults = {
            "tensor_id": None,
            "encoding": TensorEncoding.FULL,
            "bit_length": numel,
            "value_count": numel,
            "bitmap_offset": offset,
            "value_offset": offset,
        }
        for key, value in defaults.items():
            self.__dict__.setdefault(key, value)
        if not isinstance(self.encoding, TensorEncoding):
            self.encoding = TensorEncoding(int(self.encoding))


@dataclass
class MetaFrame:
    """Control frame for bucket transmission.

    Attributes:
        is_end: Stream termination flag
        tensor_specs: List of tensor specifications in current bucket
        payload_numel: Total number of elements in the payload buffer
    """
    is_end: bool = False
    tensor_specs: list[TensorSpec] = field(default_factory=list)
    payload_numel: int = 0
    protocol_version: int = PROTOCOL_VERSION
    sync_mode: SyncMode = SyncMode.FULL
    table_epoch: int = 0
    attempt_id: int = 0
    base_version: int = 0
    target_version: int = 0
    group_epoch: int = 0
    bucket_seq: int = 0
    aborted: bool = False
    abort_reason: str = ""

    def __post_init__(self) -> None:
        if self.protocol_version is None:
            self.protocol_version = PROTOCOL_VERSION
        self.sync_mode = _coerce_sync_mode(self.sync_mode)

    def __setstate__(self, state):
        self.__dict__.update(state)
        defaults = {
            "tensor_specs": [],
            "payload_numel": 0,
            "protocol_version": LEGACY_PROTOCOL_VERSION,
            "sync_mode": SyncMode.FULL,
            "table_epoch": 0,
            "attempt_id": 0,
            "base_version": 0,
            "target_version": 0,
            "group_epoch": 0,
            "bucket_seq": 0,
            "aborted": False,
            "abort_reason": "",
        }
        for key, value in defaults.items():
            self.__dict__.setdefault(key, value)
        self.sync_mode = _coerce_sync_mode(self.sync_mode)

    def serialize(self) -> bytes:
        """Serialize MetaFrame to bytes for transmission."""
        return pickle.dumps(self)

    @classmethod
    def deserialize(cls, data: bytes) -> "MetaFrame":
        """Deserialize bytes to MetaFrame."""
        result: "MetaFrame" = pickle.loads(data)
        if not isinstance(result, MetaFrame):
            raise TypeError(
                f"Deserialized object is not a MetaFrame: got {type(result)!r}"
            )
        return result


def validate_frame_meta(
    meta: MetaFrame,
    *,
    expected_attempt_id: int | None = None,
    expected_table_epoch: int | None = None,
    expected_sync_mode: SyncMode | str | None = None,
    expected_protocol_version: int | None = None,
    expected_base_version: int | None = None,
    expected_target_version: int | None = None,
    expected_group_epoch: int | None = None,
) -> None:
    if expected_attempt_id is not None and meta.attempt_id != expected_attempt_id:
        raise StaleAttemptError(
            f"stale attempt_id {meta.attempt_id}, expected {expected_attempt_id}"
        )
    if expected_table_epoch is not None and meta.table_epoch != expected_table_epoch:
        raise ProtocolError(
            f"table_epoch mismatch: frame {meta.table_epoch}, expected {expected_table_epoch}"
        )
    if expected_sync_mode is not None:
        mode = _coerce_sync_mode(expected_sync_mode)
        if meta.sync_mode is not mode:
            raise ProtocolError(
                f"sync_mode mismatch: frame {meta.sync_mode.value}, expected {mode.value}"
            )
    if expected_protocol_version is not None and meta.protocol_version != expected_protocol_version:
        raise ProtocolError(
            f"protocol_version mismatch: frame {meta.protocol_version}, "
            f"expected {expected_protocol_version}"
        )
    if expected_base_version is not None and meta.base_version != expected_base_version:
        raise ProtocolError(
            f"base_version mismatch: frame {meta.base_version}, expected "
            f"{expected_base_version}"
        )
    if expected_target_version is not None and meta.target_version != expected_target_version:
        raise ProtocolError(
            f"target_version mismatch: frame {meta.target_version}, expected "
            f"{expected_target_version}"
        )
    if expected_group_epoch is not None and meta.group_epoch != expected_group_epoch:
        raise ProtocolError(
            f"group_epoch mismatch: frame {meta.group_epoch}, expected "
            f"{expected_group_epoch}"
        )
    if meta.sync_mode is SyncMode.DELTA and not supports_delta(meta.protocol_version):
        raise ProtocolVersionError(
            f"protocol_version {meta.protocol_version} cannot carry DELTA frames"
        )


def validate_manifest_entries(entries) -> int:
    """Validate ordered, contiguous tensor ids and unique names in a manifest."""
    if not isinstance(entries, (tuple, list)):
        raise ProtocolError("manifest must be an ordered sequence")
    seen_names: set[str] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, ManifestEntry):
            raise ProtocolError(
                f"manifest entry {index} is not a ManifestEntry: {type(entry)!r}"
            )
        if entry.tensor_id != index:
            raise ProtocolError(
                f"manifest tensor_id {entry.tensor_id} at position {index}; "
                "ids must be contiguous and in order"
            )
        if entry.hf_name in seen_names:
            raise ProtocolError(f"duplicate manifest hf_name {entry.hf_name!r}")
        seen_names.add(entry.hf_name)
        if any(int(dim) < 0 for dim in entry.shape):
            raise ProtocolError(
                f"manifest entry {entry.tensor_id} has negative shape {entry.shape}"
            )
        str_to_dtype(entry.dtype)
    return len(entries)


def _element_size_for_dtype(dtype_str: str) -> int:
    return torch.empty((), dtype=str_to_dtype(dtype_str)).element_size()


def _validate_spec_intervals(spec: TensorSpec, entry: ManifestEntry, payload_numel: int):
    if spec.tensor_id is None:
        raise ProtocolError(f"spec {spec.name!r} has no tensor_id")
    if spec.tensor_id != entry.tensor_id:
        raise ProtocolError(
            f"spec tensor_id {spec.tensor_id} != manifest {entry.tensor_id}"
        )
    if spec.name != entry.hf_name:
        raise ProtocolError(
            f"spec name {spec.name!r} != manifest {entry.hf_name!r}"
        )
    if tuple(spec.shape) != tuple(entry.shape):
        raise ProtocolError(
            f"spec {spec.name!r} shape {tuple(spec.shape)} != manifest {entry.shape}"
        )
    if str(spec.dtype) != str(entry.dtype):
        raise ProtocolError(
            f"spec {spec.name!r} dtype {spec.dtype} != manifest {entry.dtype}"
        )
    numel = math.prod(entry.shape)
    if spec.bit_length != numel:
        raise ProtocolError(
            f"spec {spec.name!r} bit_length {spec.bit_length} != manifest N {numel}"
        )
    elem_size = _element_size_for_dtype(entry.dtype)
    intervals: list[tuple[int, int]] = []
    if spec.encoding is TensorEncoding.SKIP:
        if spec.value_count != 0:
            raise ProtocolError(f"SKIP spec {spec.name!r} has values")
        return intervals
    if spec.bitmap_offset < 0 or spec.value_offset < 0:
        raise ProtocolError(f"spec {spec.name!r} has negative offsets")
    if spec.value_count < 0 or spec.value_count > numel:
        raise ProtocolError(
            f"spec {spec.name!r} value_count {spec.value_count} outside [0, {numel}]"
        )
    if spec.encoding is TensorEncoding.DELTA:
        bitmap_bytes = (numel + 7) // 8
        bitmap_end = spec.bitmap_offset + bitmap_bytes
        value_bytes = spec.value_count * elem_size
        value_end = spec.value_offset + value_bytes
        if spec.value_offset < bitmap_end:
            raise ProtocolError(
                f"DELTA spec {spec.name!r} values overlap/precede bitmap bytes"
            )
        if bitmap_end > payload_numel or value_end > payload_numel:
            raise ProtocolError(f"DELTA spec {spec.name!r} exceeds frame payload")
        if bitmap_bytes:
            intervals.append((spec.bitmap_offset, bitmap_end))
        if value_bytes:
            intervals.append((spec.value_offset, value_end))
        return intervals
    if spec.encoding is TensorEncoding.FULL:
        if spec.value_count != numel:
            raise ProtocolError(
                f"FULL spec {spec.name!r} value_count {spec.value_count} != N {numel}"
            )
        value_bytes = numel * elem_size
        value_end = spec.value_offset + value_bytes
        if value_end > payload_numel:
            raise ProtocolError(f"FULL spec {spec.name!r} exceeds frame payload")
        if value_bytes:
            intervals.append((spec.value_offset, value_end))
        return intervals
    raise ProtocolError(f"spec {spec.name!r} has invalid encoding {spec.encoding}")


def validate_tensor_spec(
    spec: TensorSpec, entry: ManifestEntry, payload_numel: int | None = None
) -> None:
    """Validate one TensorSpec against its manifest entry and frame bounds."""
    if payload_numel is None:
        payload_numel = max(spec.value_offset, spec.bitmap_offset)
    _validate_spec_intervals(spec, entry, payload_numel)


def validate_frame_tensor_specs(
    meta: MetaFrame, manifest_by_id, *, payload_numel: int | None = None
) -> None:
    """Validate every spec against the manifest and exact frame byte coverage."""
    if payload_numel is None:
        payload_numel = meta.payload_numel
    if payload_numel < 0:
        raise ProtocolError("negative frame payload_numel")
    intervals: list[tuple[int, int]] = []
    seen_ids: set[int] = set()
    for spec in meta.tensor_specs:
        if spec.tensor_id is None or spec.tensor_id not in manifest_by_id:
            raise ProtocolError(f"unknown tensor_id {spec.tensor_id} in frame")
        if spec.tensor_id in seen_ids:
            raise ProtocolError(f"duplicate tensor_id {spec.tensor_id} in frame")
        seen_ids.add(spec.tensor_id)
        entry = manifest_by_id[spec.tensor_id]
        intervals.extend(_validate_spec_intervals(spec, entry, payload_numel))
    if not intervals:
        if payload_numel != 0:
            raise ProtocolError(
                f"frame has {payload_numel} payload bytes but no tensor segments"
            )
        return
    intervals.sort()
    cursor = 0
    for start, end in intervals:
        if start != cursor:
            raise ProtocolError(
                f"frame payload segments overlap or leave gaps at byte {cursor}"
            )
        cursor = end
    if cursor != payload_numel:
        raise ProtocolError(
            f"frame payload segments end at {cursor}, expected {payload_numel}"
        )


def str_to_dtype(dtype_str: str) -> torch.dtype:
    """Convert string representation to torch dtype."""
    dtype_map = {
        "torch.float16": torch.float16,
        "torch.bfloat16": torch.bfloat16,
        "torch.float32": torch.float32,
        "torch.float64": torch.float64,
        "torch.int8": torch.int8,
        "torch.int16": torch.int16,
        "torch.int32": torch.int32,
        "torch.int64": torch.int64,
        "torch.uint8": torch.uint8,
        "torch.bool": torch.bool,
    }
    try:
        return dtype_map[dtype_str]
    except KeyError:
        try:
            attr = getattr(torch, dtype_str.split(".")[-1])
        except AttributeError:
            raise ValueError(f"Unknown dtype string: {dtype_str}")
        if not isinstance(attr, torch.dtype):
            raise ValueError(f"'{dtype_str}' does not resolve to a torch.dtype")
        return attr
