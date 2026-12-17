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
    normalized = sorted(
        (ManifestEntry(int(e.tensor_id), str(e.hf_name), tuple(int(d) for d in e.shape), str(e.dtype)) for e in entries),
        key=lambda entry: entry.tensor_id,
    )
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
    table_epoch: int = 0
    attempt_id: int = 0
    base_version: int = 0
    target_version: int = 0
    group_epoch: int = 0
    manifest: list[ManifestEntry] = field(default_factory=list)
    manifest_digest: str = ""
    plan: bytes = b""
    tensor_count: int = 0

    def __post_init__(self) -> None:
        self.sync_mode = _coerce_sync_mode(self.sync_mode)
        if not isinstance(self.manifest, list):
            self.manifest = list(self.manifest)
        if isinstance(self.plan, (bytearray, memoryview)):
            self.plan = bytes(self.plan)
        if self.sync_mode is SyncMode.DELTA and not supports_delta(self.protocol_version):
            raise ProtocolVersionError(
                f"protocol_version {self.protocol_version} cannot carry DELTA plans"
            )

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
    if meta.sync_mode is SyncMode.DELTA and not supports_delta(meta.protocol_version):
        raise ProtocolVersionError(
            f"protocol_version {meta.protocol_version} cannot carry DELTA frames"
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
