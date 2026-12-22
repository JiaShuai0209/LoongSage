"""Read-only safetensors header index used for unknown-mapping FULL outputs.

Only the JSON header of each safetensors shard is read; tensor data is never
mapped or loaded.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Optional

import torch


class CheckpointHeaderError(RuntimeError):
    """The HF checkpoint safetensors header could not be read."""


class MappingShapeUnavailable(RuntimeError):
    """An unknown-mapping HF output has no shape/dtype in the checkpoint header."""


_DTYPE_BY_SAFETENSORS = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}


def _read_safetensors_header(path: Path) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    try:
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise CheckpointHeaderError(f"truncated safetensors header: {path}")
            (header_len,) = struct.unpack("<Q", prefix)
            if header_len == 0 or header_len > 1 << 30:
                raise CheckpointHeaderError(
                    f"invalid safetensors header length {header_len}: {path}"
                )
            raw = handle.read(header_len)
    except OSError as exc:
        raise CheckpointHeaderError(f"cannot read {path}: {exc}") from exc
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointHeaderError(f"malformed safetensors header {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise CheckpointHeaderError(f"safetensors header is not an object: {path}")
    result: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise CheckpointHeaderError(f"bad tensor metadata for {name!r} in {path}")
        dtype_key = str(meta.get("dtype", "")).upper()
        dtype = _DTYPE_BY_SAFETENSORS.get(dtype_key)
        if dtype is None:
            raise CheckpointHeaderError(
                f"unsupported safetensors dtype {dtype_key!r} for {name!r} in {path}"
            )
        shape = tuple(int(d) for d in meta.get("shape", ()))
        result[str(name)] = (shape, dtype)
    return result


class SafetensorsHeaderIndex:
    """Lazy ``export name -> (shape, dtype)`` lookup over a checkpoint dir/file."""

    def __init__(self, checkpoint_path: str | Path) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self._weight_map: Optional[dict[str, str]] = None
        self._all_files: list[Path] = []
        self._headers: dict[Path, dict[str, tuple[tuple[int, ...], torch.dtype]]] = {}
        if self.checkpoint_path.is_file():
            if self.checkpoint_path.suffix != ".safetensors":
                raise CheckpointHeaderError(
                    f"checkpoint file is not safetensors: {self.checkpoint_path}"
                )
            self._all_files = [self.checkpoint_path]
            return
        if not self.checkpoint_path.is_dir():
            raise CheckpointHeaderError(
                f"checkpoint path does not exist: {self.checkpoint_path}"
            )
        index_path = self.checkpoint_path / "model.safetensors.index.json"
        if index_path.is_file():
            try:
                index = json.loads(index_path.read_text())
                weight_map = index["weight_map"]
                self._weight_map = {str(k): str(v) for k, v in weight_map.items()}
            except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
                raise CheckpointHeaderError(
                    f"malformed safetensors index {index_path}: {exc}"
                ) from exc
            return
        files = sorted(self.checkpoint_path.glob("*.safetensors"))
        if not files:
            raise CheckpointHeaderError(
                f"no safetensors files under {self.checkpoint_path}"
            )
        self._all_files = files

    def _header_for(self, path: Path):
        if path not in self._headers:
            self._headers[path] = _read_safetensors_header(path)
        return self._headers[path]

    def total_bytes(self) -> int:
        """Total tensor bytes across all shards described by the headers."""
        if self._weight_map is not None:
            files = sorted({self.checkpoint_path / rel for rel in self._weight_map.values()})
        else:
            files = list(self._all_files)
        total = 0
        for path in files:
            for shape, dtype in self._header_for(path).values():
                numel = 1
                for dim in shape:
                    numel *= int(dim)
                total += numel * torch.empty((), dtype=dtype).element_size()
        return int(total)

    def lookup(self, name: str) -> Optional[tuple[tuple[int, ...], torch.dtype]]:
        if self._weight_map is not None:
            shard = self._weight_map.get(name)
            if shard is None:
                return None
            return self._header_for(self.checkpoint_path / shard).get(name)
        for path in self._all_files:
            found = self._header_for(path).get(name)
            if found is not None:
                return found
        return None
