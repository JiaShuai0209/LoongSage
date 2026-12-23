"""Strict delta-sync config parsing (keys live in conf/default.yaml only)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from coda.transfer_mesh.protocol import (
    LEGACY_PROTOCOL_VERSION,
    PROTOCOL_VERSION,
    TransferMode,
)


@dataclass(frozen=True)
class DeltaSyncConfig:
    mode: TransferMode
    timeout_seconds: float
    dense_fallback_byte_ratio: float
    index_encoding: bool
    periodic_full_interval: int


def required_config(obj: Any, path: str) -> Any:
    current = obj
    for part in path.split("."):
        if isinstance(current, Mapping):
            if part not in current:
                raise KeyError(f"missing config key {path!r} (at {part!r})")
            current = current[part]
        else:
            if not hasattr(current, part):
                raise AttributeError(f"missing config key {path!r} (at {part!r})")
            current = getattr(current, part)
    return current


def parse_delta_sync_config(config: Any) -> DeltaSyncConfig:
    """Read ``transfer_mesh.delta_sync`` strictly (no in-code defaults)."""
    raw_mode = required_config(config, "transfer_mesh.delta_sync.mode")
    try:
        mode = TransferMode(str(raw_mode).upper())
    except ValueError as exc:
        raise ValueError(
            f"invalid transfer_mesh.delta_sync.mode {raw_mode!r}; expected A or C"
        ) from exc
    timeout = float(required_config(config, "transfer_mesh.delta_sync.timeout"))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(
            f"transfer_mesh.delta_sync.timeout must be finite and positive, got {timeout}"
        )
    dense_ratio = float(
        required_config(config, "transfer_mesh.delta_sync.dense_fallback_byte_ratio")
    )
    if dense_ratio < 0:
        raise ValueError(
            "transfer_mesh.delta_sync.dense_fallback_byte_ratio must be non-negative, "
            f"got {dense_ratio}"
        )
    index_encoding = bool(
        required_config(config, "transfer_mesh.delta_sync.index_encoding")
    )
    periodic_raw = required_config(
        config, "transfer_mesh.delta_sync.periodic_full_interval"
    )
    if isinstance(periodic_raw, bool) or not isinstance(periodic_raw, int):
        raise ValueError(
            "transfer_mesh.delta_sync.periodic_full_interval must be an int >= 0, "
            f"got {periodic_raw!r}"
        )
    if periodic_raw < 0:
        raise ValueError(
            "transfer_mesh.delta_sync.periodic_full_interval must be >= 0, "
            f"got {periodic_raw}"
        )
    colocate = bool(required_config(config, "colocate"))
    fully_async = bool(required_config(config, "fully_async.enable"))
    if mode is TransferMode.C and colocate:
        raise ValueError(
            f"transfer_mesh.delta_sync.mode={mode.value} requires colocate=false "
            "(separated training/rollout deployment)"
        )
    if mode is TransferMode.C and fully_async:
        raise ValueError(
            "transfer_mesh.delta_sync.mode=C does not support fully_async.enable=true"
        )
    return DeltaSyncConfig(
        mode=mode,
        timeout_seconds=timeout,
        dense_fallback_byte_ratio=dense_ratio,
        index_encoding=index_encoding,
        periodic_full_interval=periodic_raw,
    )


@dataclass(frozen=True)
class WeightSyncSettings:
    train_world_size: int
    rollout_world_size: int
    rollout_engine_count: int
    mode: TransferMode
    protocol_version: int
    timeout_seconds: float
    use_fault_tolerance: bool
    dense_fallback_byte_ratio: float
    index_encoding: bool
    periodic_full_interval: int

    @property
    def delta_enabled(self) -> bool:
        return self.mode is TransferMode.C

    @property
    def delta_capable(self) -> bool:
        return self.delta_enabled and int(self.protocol_version) >= PROTOCOL_VERSION

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        train_world_size: int,
        rollout_world_size: int,
        rollout_engine_count: int,
        mode_override: Optional[TransferMode] = None,
    ) -> "WeightSyncSettings":
        parsed = parse_delta_sync_config(config)
        mode = parsed.mode if mode_override is None else mode_override
        if not isinstance(mode, TransferMode):
            raise TypeError(f"mode_override must be TransferMode, got {mode!r}")
        return cls(
            train_world_size=int(train_world_size),
            rollout_world_size=int(rollout_world_size),
            rollout_engine_count=int(rollout_engine_count),
            mode=mode,
            protocol_version=(
                PROTOCOL_VERSION if mode is TransferMode.C else LEGACY_PROTOCOL_VERSION
            ),
            timeout_seconds=parsed.timeout_seconds,
            use_fault_tolerance=bool(
                required_config(config, "rollout.use_fault_tolerance")
            ),
            dense_fallback_byte_ratio=parsed.dense_fallback_byte_ratio,
            index_encoding=parsed.index_encoding,
            periodic_full_interval=parsed.periodic_full_interval,
        )
