"""Receiver-side recording and delta application for SGLang-style loaders.

Full rounds are loaded through the model's original ``load_weights`` under a
``TorchDispatchMode`` recorder.  Pure affine ``copy_`` slices from an HF source
tensor to a parameter storage become ``SliceTarget`` entries; other reads of an
HF source mark it non-direct (and group multiple sources read by one op).
Every write to a parameter storage is monitored, so a copy followed by an
in-place rewrite exits the direct-write set.  Delta rounds apply direct writes
under ``torch.no_grad()`` through ``param.data`` and feed any FULL/dependency
tensors to the original loader in one pass; ``post_load_weights`` is always
called explicitly after a delta round (M2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Sequence

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from coda.delta_sync import bitmap
from coda.delta_sync.plan import Plan
from coda.delta_sync.types import TensorEncoding
from coda.transfer_mesh.protocol import (
    ManifestEntry,
    MetaFrame,
    ProtocolError,
    RoundControl,
    SyncMode,
    TensorSpec,
    manifest_digest,
    str_to_dtype,
    supports_delta,
    validate_frame_meta,
)


class DirectWriteError(RuntimeError):
    """Base error for recording/application failures."""


class LayoutError(DirectWriteError):
    """Recorded parameter layout no longer matches the current model."""


class RecordingError(DirectWriteError):
    """Invalid recording coverage/input."""


class StreamError(DirectWriteError):
    """Malformed or incomplete delta frame stream."""


@dataclass(frozen=True)
class SourceInfo:
    name: str
    tensor_id: int
    storage_ptr: int
    storage_nbytes: int
    storage_offset: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: torch.dtype
    contiguous: bool


@dataclass(frozen=True)
class ParamLayout:
    name: str
    data_ptr: int
    storage_nbytes: int
    storage_offset: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: torch.dtype

    @classmethod
    def from_param(cls, name: str, param: torch.Tensor) -> "ParamLayout":
        storage = param.untyped_storage()
        return cls(
            name=name,
            data_ptr=storage.data_ptr(),
            storage_nbytes=storage.nbytes(),
            storage_offset=param.storage_offset(),
            shape=tuple(param.shape),
            strides=tuple(param.stride()),
            dtype=param.dtype,
        )

    def matches(self, param: torch.Tensor) -> bool:
        current = ParamLayout.from_param(self.name, param)
        return current == self


@dataclass(frozen=True)
class SliceTarget:
    tensor_id: int
    source_name: str
    src_root_shape: tuple[int, ...]
    src_starts: tuple[int, ...]
    src_view_shape: tuple[int, ...]
    axis_map: tuple[int, ...]
    param_name: str
    dst_base: int
    dst_strides: tuple[int, ...]
    dtype: torch.dtype
    alias_id: int
    layout_epoch: int


@dataclass
class Recording:
    table_epoch: int
    manifest: tuple[ManifestEntry, ...]
    manifest_digest: str
    source_tensor_ids: dict[str, int]
    slice_targets: tuple[SliceTarget, ...]
    targets_by_tensor_id: dict[int, tuple[SliceTarget, ...]]
    targets_by_param: dict[str, tuple[SliceTarget, ...]]
    non_direct_names: frozenset[str]
    dependency_groups: tuple[tuple[str, ...], ...]
    param_layouts: dict[str, ParamLayout]
    static_excluded: frozenset[str]
    unconsumed_sources: frozenset[str]
    unconsumed_source_elements: dict[str, int]
    coverage_ok: bool
    invalid_reasons: tuple[str, ...]
    expected_device: torch.device


def _storage_key(tensor: torch.Tensor):
    storage = tensor.untyped_storage()
    return (storage.data_ptr(), storage.nbytes())


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    running = 1
    for index in range(len(shape) - 1, -1, -1):
        strides[index] = running
        running *= shape[index]
    return tuple(strides)


def _iter_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_tensors(item)


_VIEW_OPS = {
    "slice",
    "view",
    "_unsafe_view",
    "reshape",
    "transpose",
    "t",
    "permute",
    "select",
    "unsqueeze",
    "squeeze",
    "expand",
    "alias",
    "detach",
    "as_strided",
    "narrow",
    "split",
    "chunk",
}
_METADATA_INPLACE_OPS = {"detach_", "requires_grad_", "retain_grad"}


class LoadRecorder(TorchDispatchMode):
    """Records affine HF-source -> parameter slices during a full load."""

    def __init__(
        self,
        model: torch.nn.Module,
        manifest: Sequence[ManifestEntry],
        *,
        table_epoch: int,
        static_excluded: Iterable[str] = (),
        expected_device: str | torch.device = "cuda",
    ) -> None:
        super().__init__()
        self.model = model
        self.manifest = tuple(manifest)
        self.table_epoch = table_epoch
        self.static_excluded = frozenset(static_excluded)
        self.expected_device = torch.device(expected_device)
        self._manifest_by_name = {
            entry.hf_name: entry for entry in self.manifest
        }
        if len(self._manifest_by_name) != len(self.manifest):
            raise RecordingError("manifest contains duplicate hf_name entries")
        self._params_by_storage: dict[tuple[int, int], list[tuple[str, torch.nn.Parameter]]] = {}
        self._param_layouts_start: dict[str, ParamLayout] = {}
        for name, param in model.named_parameters():
            if name in self.static_excluded:
                continue
            key = _storage_key(param)
            self._params_by_storage.setdefault(key, []).append((name, param))
            self._param_layouts_start[name] = ParamLayout.from_param(name, param)
        self._source_by_name: dict[str, SourceInfo] = {}
        self._source_by_storage: dict[tuple[int, int], SourceInfo] = {}
        self._targets_by_param: dict[str, list[SliceTarget]] = {}
        self._fills_by_param: dict[str, list[tuple[int, int, object]]] = {}
        self._non_direct_params: set[str] = set()
        self._non_direct_names: set[str] = set()
        self._dependency_groups: set[tuple[str, ...]] = set()
        self._invalid_reasons: list[str] = []
        self._observed_sources: list[str] = []
        self._in_dispatch = False

    # ------------------------------------------------------------------
    # Source registration
    # ------------------------------------------------------------------
    def observe_source(self, name: str, tensor: torch.Tensor) -> None:
        if tensor.device != self.expected_device:
            raise RecordingError(
                f"HF source {name!r} is on {tensor.device}, expected "
                f"{self.expected_device}"
            )
        if name in self.static_excluded:
            return
        entry = self._manifest_by_name.get(name)
        if entry is None:
            raise RecordingError(
                f"HF source {name!r} is not present in the round manifest"
            )
        if tuple(tensor.shape) != entry.shape:
            raise RecordingError(
                f"HF source {name!r} shape {tuple(tensor.shape)} != manifest "
                f"{entry.shape}"
            )
        if str(tensor.dtype) != entry.dtype:
            raise RecordingError(
                f"HF source {name!r} dtype {tensor.dtype} != manifest {entry.dtype}"
            )
        info = SourceInfo(
            name=name,
            tensor_id=entry.tensor_id,
            storage_ptr=tensor.untyped_storage().data_ptr(),
            storage_nbytes=tensor.untyped_storage().nbytes(),
            storage_offset=tensor.storage_offset(),
            shape=tuple(tensor.shape),
            strides=tuple(tensor.stride()),
            dtype=tensor.dtype,
            contiguous=tensor.is_contiguous(),
        )
        self._source_by_name[name] = info
        self._source_by_storage[_storage_key(tensor)] = info
        if name not in self._observed_sources:
            self._observed_sources.append(name)

    # ------------------------------------------------------------------
    # Dispatch hooks
    # ------------------------------------------------------------------
    def _mark_source_non_direct(self, names: Iterable[str]) -> None:
        names = list(names)
        for name in names:
            self._non_direct_names.add(name)
        if len(set(names)) > 1:
            self._dependency_groups.add(tuple(sorted(set(names))))

    def _params_for(self, tensor: torch.Tensor):
        return self._params_by_storage.get(_storage_key(tensor), [])

    def _mark_param_non_direct(self, param_names: Iterable[str], reason: str) -> None:
        for name in param_names:
            if name not in self._non_direct_params:
                self._non_direct_params.add(name)
                self._invalid_reasons.append(f"{name}: {reason}")

    def _source_names_in(self, args, kwargs) -> list[str]:
        names: list[str] = []
        for value in (args, kwargs or {}):
            for tensor in _iter_tensors(value):
                info = self._source_by_storage.get(_storage_key(tensor))
                if info is not None and info.name not in names:
                    names.append(info.name)
        return names

    def _handle_copy(self, dst: torch.Tensor, src: torch.Tensor) -> None:
        dst_params = self._params_for(dst)
        src_info = self._source_by_storage.get(_storage_key(src))
        if dst_params:
            if len(dst_params) > 1:
                self._mark_param_non_direct(
                    [name for name, _ in dst_params],
                    "parameter storage shared by multiple parameters",
                )
                return
            param_name, param = dst_params[0]
            if src_info is None:
                self._mark_param_non_direct(
                    [param_name], "copy from an unregistered/derived source"
                )
                return
            if dst.dtype != src.dtype:
                self._mark_source_non_direct([src_info.name])
                self._mark_param_non_direct(
                    [param_name], f"dtype cast copy from {src_info.name}"
                )
                return
            target = self._build_slice_target(
                src_info, src, dst, param_name, param
            )
            if target is None:
                self._mark_source_non_direct([src_info.name])
                self._mark_param_non_direct(
                    [param_name],
                    f"copy from {src_info.name} is not an affine slice",
                )
                return
            self._targets_by_param.setdefault(param_name, []).append(target)
            return
        if src_info is not None:
            # Reading an HF source into a non-parameter tensor is not direct.
            self._mark_source_non_direct([src_info.name])

    def _build_slice_target(
        self,
        source: SourceInfo,
        src_view: torch.Tensor,
        dst_view: torch.Tensor,
        param_name: str,
        param: torch.Tensor,
    ) -> Optional[SliceTarget]:
        if not source.contiguous or not param.is_contiguous():
            return None
        src_shape = tuple(src_view.shape)
        dst_shape = tuple(dst_view.shape)
        if src_shape != dst_shape:
            return None
        src_strides = tuple(src_view.stride())
        dst_strides = tuple(dst_view.stride())
        if any(stride < 0 for stride in (*src_strides, *dst_strides)):
            return None
        root_shape = source.shape
        root_strides = _contiguous_strides(root_shape)
        src_base = src_view.storage_offset() - source.storage_offset
        if src_base < 0:
            return None
        # Decompose the base storage offset into root-axis starts.
        starts = []
        rem = src_base
        for dim, stride in zip(root_shape, root_strides):
            start = rem // stride
            rem %= stride
            if start >= dim:
                return None
            starts.append(start)
        if rem != 0:
            return None
        # Map each view dimension to a distinct root axis by stride.
        axis_map = []
        used_axes: set[int] = set()
        for view_dim, view_stride in enumerate(src_strides):
            matched = None
            for axis, (root_stride, root_dim) in enumerate(
                zip(root_strides, root_shape)
            ):
                if axis in used_axes:
                    continue
                if root_stride == view_stride and src_shape[view_dim] <= root_dim:
                    matched = axis
                    break
            if matched is None:
                return None
            axis_map.append(matched)
            used_axes.add(matched)
        for view_dim, axis in enumerate(axis_map):
            if starts[axis] + src_shape[view_dim] > root_shape[axis]:
                return None
        dst_base = dst_view.storage_offset() - param.storage_offset()
        if dst_base < 0:
            return None
        max_dst = dst_base
        for size, stride in zip(dst_shape, dst_strides):
            if size > 0:
                max_dst += (size - 1) * stride
        if max_dst >= param.numel():
            return None
        return SliceTarget(
            tensor_id=source.tensor_id,
            source_name=source.name,
            src_root_shape=root_shape,
            src_starts=tuple(starts),
            src_view_shape=src_shape,
            axis_map=tuple(axis_map),
            param_name=param_name,
            dst_base=dst_base,
            dst_strides=dst_strides,
            dtype=source.dtype,
            alias_id=param.untyped_storage().data_ptr(),
            layout_epoch=self.table_epoch,
        )

    def _handle_fill(self, dst: torch.Tensor, value) -> None:
        param_list = self._params_for(dst)
        if not param_list:
            src_info = self._source_by_storage.get(_storage_key(dst))
            if src_info is not None:
                self._mark_source_non_direct([src_info.name])
            return
        if len(param_list) > 1:
            self._mark_param_non_direct(
                [name for name, _ in param_list],
                "parameter storage shared by multiple parameters",
            )
            return
        param_name, param = param_list[0]
        if not dst.is_contiguous():
            self._mark_param_non_direct(
                [param_name], "non-contiguous fill into parameter"
            )
            return
        start = dst.storage_offset() - param.storage_offset()
        length = dst.numel()
        if start < 0 or start + length > param.numel():
            self._mark_param_non_direct(
                [param_name], "fill range outside parameter storage"
            )
            return
        self._fills_by_param.setdefault(param_name, []).append(
            (start, length, value)
        )

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self._in_dispatch:
            return func(*args, **(kwargs or {}))
        kwargs = kwargs or {}
        schema = getattr(func, "_schema", None)
        op_name = schema.name.split("::")[-1] if schema is not None else str(func)

        # Parameter views are not writes; copy_ and fills are handled below.
        if op_name == "copy_":
            self._in_dispatch = True
            try:
                self._handle_copy(args[0], args[1])
                return func(*args, **kwargs)
            finally:
                self._in_dispatch = False
        if op_name in {"fill_", "zero_"}:
            self._in_dispatch = True
            try:
                value = args[1] if op_name == "fill_" and len(args) > 1 else 0
                self._handle_fill(args[0], value)
                return func(*args, **kwargs)
            finally:
                self._in_dispatch = False

        self._in_dispatch = True
        try:
            read_names = self._source_names_in(args, kwargs)
            if read_names and op_name not in _VIEW_OPS:
                self._mark_source_non_direct(read_names)
            output = func(*args, **kwargs)
            if op_name not in _VIEW_OPS and op_name not in _METADATA_INPLACE_OPS:
                written_params: list[str] = []
                for tensor in _iter_tensors(output):
                    for name, _param in self._params_for(tensor):
                        if name not in written_params:
                            written_params.append(name)
                if written_params:
                    self._mark_param_non_direct(
                        written_params,
                        f"unmonitored write op {op_name}",
                    )
            return output
        finally:
            self._in_dispatch = False

    # ------------------------------------------------------------------
    # Finish / coverage validation
    # ------------------------------------------------------------------
    def _offsets_from_box(
        self, base: int, shape: tuple[int, ...], strides: tuple[int, ...]
    ) -> torch.Tensor:
        total = 1
        for dim in shape:
            total *= dim
        if total == 0:
            return torch.empty(0, dtype=torch.int64)
        indices = torch.arange(total, dtype=torch.int64)
        rem = indices
        offsets = torch.full((total,), base, dtype=torch.int64)
        for dim, stride in zip(reversed(shape), reversed(strides)):
            if dim == 0:
                continue
            coord = rem % dim
            rem = rem // dim
            offsets = offsets + coord * stride
        return offsets

    def _validate_param_targets(
        self, param_name: str, param: torch.Tensor
    ) -> tuple[bool, list[SliceTarget], str | None]:
        targets = self._targets_by_param.get(param_name, [])
        fills = self._fills_by_param.get(param_name, [])
        if not targets:
            if fills:
                # A fill-only parameter is not directly writable; keep as full.
                return False, [], None
            return False, [], None
        if param_name in self._non_direct_params:
            return False, [], "parameter marked non-direct by a prior write"
        if not param.is_contiguous():
            return False, [], "parameter is not contiguous"
        for target in targets:
            if target.dtype != param.dtype:
                return False, [], "target dtype mismatch"
        # Exact offset coverage for reasonable validation sizes; large tensors
        # fall back to volume/bounds checks.
        if param.numel() <= 1_000_000:
            mask = torch.zeros(param.numel(), dtype=torch.bool)
            for target in targets:
                offsets = self._offsets_from_box(
                    target.dst_base,
                    target.src_view_shape,
                    target.dst_strides,
                )
                if offsets.numel() and (
                    bool((offsets < 0).any()) or bool((offsets >= param.numel()).any())
                ):
                    return False, [], "target destination outside parameter"
                if offsets.numel() and bool(mask[offsets].any()):
                    return False, [], "overlapping target writes"
                if offsets.numel():
                    mask[offsets] = True
            for start, length, _value in fills:
                if length == 0:
                    continue
                offsets = torch.arange(start, start + length, dtype=torch.int64)
                if bool(mask[offsets].any()):
                    return False, [], "fill overlaps affine target"
                mask[offsets] = True
            if not bool(mask.all()):
                return False, [], "parameter storage not fully covered"
            return True, targets, None
        # Large-parameter fallback: bounds + volume conservation.
        total = 0
        intervals: list[tuple[int, int]] = []
        for target in targets:
            max_off = target.dst_base
            for dim, stride in zip(target.src_view_shape, target.dst_strides):
                if dim > 0:
                    max_off += (dim - 1) * stride
            if target.dst_base < 0 or max_off >= param.numel():
                return False, [], "target destination outside parameter"
            volume = math.prod(target.src_view_shape)
            total += volume
            intervals.append((target.dst_base, max_off))
        for start, length, _value in fills:
            if start < 0 or start + length > param.numel():
                return False, [], "fill outside parameter"
            for lo, hi in intervals:
                if start <= hi and lo <= start + length - 1:
                    return False, [], "fill overlaps affine target"
            total += length
        if total != param.numel():
            return False, [], "parameter storage not fully covered"
        return True, targets, None

    def finish(self) -> Recording:
        manifest = self.manifest
        manifest_by_name = self._manifest_by_name
        missing = [
            entry.hf_name
            for entry in manifest
            if entry.hf_name not in self._source_by_name
            and entry.hf_name not in self.static_excluded
        ]
        invalid_reasons = list(self._invalid_reasons)
        if missing:
            invalid_reasons.append(
                f"manifest sources not observed: {missing}"
            )

        # Drop targets whose source became non-direct.
        filtered_targets: dict[str, list[SliceTarget]] = {}
        for param_name, targets in self._targets_by_param.items():
            kept = []
            for target in targets:
                if target.source_name in self._non_direct_names:
                    self._mark_param_non_direct(
                        [param_name],
                        f"source {target.source_name} is not direct-writable",
                    )
                    continue
                kept.append(target)
            if kept:
                filtered_targets[param_name] = kept

        params_by_name = {
            name: param for name, param in self.model.named_parameters()
        }
        final_targets: dict[str, list[SliceTarget]] = {}
        for param_name, targets in filtered_targets.items():
            param = params_by_name.get(param_name)
            if param is None:
                invalid_reasons.append(f"parameter {param_name} disappeared")
                continue
            ok, valid_targets, reason = self._validate_param_targets(
                param_name, param
            )
            if ok:
                final_targets[param_name] = valid_targets
            else:
                if reason:
                    self._non_direct_params.add(param_name)
                    invalid_reasons.append(f"{param_name}: {reason}")
                # The source tensors feeding a non-direct parameter cannot be
                # handled by direct DELTA writes either.
                for target in self._targets_by_param.get(param_name, []):
                    self._non_direct_names.add(target.source_name)

        # Per-source dependency groups.
        dependency_groups = tuple(sorted(self._dependency_groups))
        targets_by_tensor: dict[int, list[SliceTarget]] = {}
        all_targets: list[SliceTarget] = []
        for targets in final_targets.values():
            for target in targets:
                targets_by_tensor.setdefault(target.tensor_id, []).append(target)
                all_targets.append(target)

        # Explicitly unconsumed sources: observed but never mapped/grouped.
        consumed_names = {t.source_name for t in all_targets} | set(
            self._non_direct_names
        )
        unconsumed = frozenset(
            name for name in self._observed_sources if name not in consumed_names
        )
        unconsumed_source_elements: dict[str, int] = {}
        for source_name, info in self._source_by_name.items():
            source_targets = [
                t for t in all_targets if t.source_name == source_name
            ]
            if not source_targets:
                if source_name not in self._non_direct_names:
                    unconsumed_source_elements[source_name] = math.prod(info.shape)
                continue
            if math.prod(info.shape) > 1_000_000:
                continue
            mask = torch.zeros(math.prod(info.shape), dtype=torch.bool)
            root_strides = _contiguous_strides(info.shape)
            for target in source_targets:
                base = sum(
                    start * stride
                    for start, stride in zip(target.src_starts, root_strides)
                )
                view_strides = tuple(
                    root_strides[axis] for axis in target.axis_map
                )
                offsets = self._offsets_from_box(
                    base, target.src_view_shape, view_strides
                )
                if offsets.numel():
                    mask[offsets] = True
            uncovered = int((~mask).sum().item())
            if uncovered:
                unconsumed_source_elements[source_name] = uncovered

        param_layouts = {}
        for name, param in self.model.named_parameters():
            if name in self.static_excluded:
                continue
            start_layout = self._param_layouts_start.get(name)
            current = ParamLayout.from_param(name, param)
            if start_layout is not None and start_layout != current:
                invalid_reasons.append(
                    f"{name}: parameter layout changed during full load"
                )
            param_layouts[name] = current

        source_tensor_ids = {
            info.name: info.tensor_id for info in self._source_by_name.values()
        }
        digest = manifest_digest(manifest)
        coverage_ok = not missing
        recording = Recording(
            table_epoch=self.table_epoch,
            manifest=manifest,
            manifest_digest=digest,
            source_tensor_ids=source_tensor_ids,
            slice_targets=tuple(all_targets),
            targets_by_tensor_id={
                tid: tuple(ts) for tid, ts in targets_by_tensor.items()
            },
            targets_by_param={
                name: tuple(ts) for name, ts in final_targets.items()
            },
            non_direct_names=frozenset(self._non_direct_names),
            dependency_groups=dependency_groups,
            param_layouts=param_layouts,
            static_excluded=self.static_excluded,
            unconsumed_sources=unconsumed,
            unconsumed_source_elements=unconsumed_source_elements,
            coverage_ok=coverage_ok,
            invalid_reasons=tuple(invalid_reasons),
            expected_device=self.expected_device,
        )
        return recording


def record_full_load(
    model: torch.nn.Module,
    named_tensors: Iterable[tuple[str, torch.Tensor]],
    *,
    manifest: Sequence[ManifestEntry],
    table_epoch: int,
    static_excluded: Iterable[str] = (),
    expected_device: str | torch.device = "cuda",
) -> Recording:
    """Run one full ``model.load_weights`` under the recording dispatcher."""
    recorder = LoadRecorder(
        model,
        manifest,
        table_epoch=table_epoch,
        static_excluded=static_excluded,
        expected_device=expected_device,
    )

    def observed_iter():
        for name, tensor in named_tensors:
            recorder.observe_source(name, tensor)
            yield (name, tensor)

    with recorder:
        model.load_weights(observed_iter())
    return recorder.finish()


# ---------------------------------------------------------------------------
# Delta application
# ---------------------------------------------------------------------------


@dataclass
class AuditMismatch:
    name: str
    byte_offset: int
    expected_byte: int
    actual_byte: int


@dataclass
class AuditResult:
    ok: bool
    mismatch: Optional[AuditMismatch]
    checked_tensors: int
    checked_bytes: int


@dataclass
class ApplyResult:
    direct_ops: int = 0
    direct_elements: int = 0
    loader_tensors: int = 0
    skipped_tensors: int = 0
    end_seen: bool = False
    post_load_weights_called: bool = False
    audit: Optional[AuditResult] = None


def _check_device(tensor: torch.Tensor, expected_device: torch.device, what: str) -> None:
    if tensor.device != expected_device:
        raise StreamError(
            f"{what} is on {tensor.device}, expected {expected_device}"
        )


def _validate_layout(model: torch.nn.Module, recording: Recording) -> dict[str, torch.nn.Parameter]:
    params = {name: param for name, param in model.named_parameters()}
    for name, layout in recording.param_layouts.items():
        param = params.get(name)
        if param is None:
            raise LayoutError(f"parameter {name!r} disappeared since recording")
        if not layout.matches(param):
            raise LayoutError(
                f"layout changed for parameter {name!r}: recorded "
                f"ptr={layout.data_ptr} shape={layout.shape} dtype={layout.dtype} "
                f"nbytes={layout.storage_nbytes}, now "
                f"{ParamLayout.from_param(name, param)}"
            )
    return params


def _decode_delta_spec(
    payload: torch.Tensor, spec: TensorSpec, expected_device: torch.device
):
    _check_device(payload, expected_device, f"payload for {spec.name!r}")
    dtype = str_to_dtype(spec.dtype)
    elem_size = torch.empty((), dtype=dtype).element_size()
    bit_length = spec.bit_length
    bitmap_bytes = bitmap.packed_bytes(bit_length)
    if spec.bitmap_offset < 0 or spec.value_offset < 0:
        raise StreamError(f"{spec.name!r}: negative payload offsets")
    bitmap_end = spec.bitmap_offset + bitmap_bytes
    value_end = spec.value_offset + spec.value_count * elem_size
    if value_end > payload.numel() or bitmap_end > payload.numel():
        raise StreamError(f"{spec.name!r}: payload bounds exceed frame bytes")
    if spec.value_offset < bitmap_end:
        raise StreamError(f"{spec.name!r}: value offsets overlap bitmap bytes")
    packed = payload[spec.bitmap_offset:bitmap_end].contiguous()
    if not bitmap.tail_is_zero(packed, bit_length):
        raise StreamError(f"{spec.name!r}: non-zero bitmap tail padding")
    popcount = bitmap.popcount(packed, bit_length)
    if popcount != spec.value_count:
        raise StreamError(
            f"{spec.name!r}: bitmap popcount {popcount} != value_count "
            f"{spec.value_count}"
        )
    mask = bitmap.unpack_bools(packed, bit_length)
    indices = torch.nonzero(mask, as_tuple=False).squeeze(1)
    values_bytes = payload[spec.value_offset:value_end].clone()
    values = values_bytes.view(dtype)
    if values.numel() != spec.value_count:
        raise StreamError(f"{spec.name!r}: value bytes do not match value_count")
    return indices, values


def _decode_full_spec(
    payload: torch.Tensor, spec: TensorSpec, expected_device: torch.device
) -> torch.Tensor:
    _check_device(payload, expected_device, f"payload for {spec.name!r}")
    dtype = str_to_dtype(spec.dtype)
    elem_size = torch.empty((), dtype=dtype).element_size()
    if spec.value_count != spec.numel():
        raise StreamError(
            f"{spec.name!r}: FULL value_count {spec.value_count} != numel {spec.numel()}"
        )
    if spec.value_offset < 0:
        raise StreamError(f"{spec.name!r}: negative value offset")
    end = spec.value_offset + spec.numel() * elem_size
    if end > payload.numel():
        raise StreamError(f"{spec.name!r}: FULL payload exceeds frame bytes")
    raw = payload[spec.value_offset:end].clone()
    return raw.view(dtype).reshape(spec.shape)


def _map_changed_indices(target: SliceTarget, indices: torch.Tensor):
    if indices.numel() == 0:
        return (
            torch.empty(0, dtype=torch.int64),
            torch.empty(0, dtype=torch.int64),
        )
    rem = indices.to(torch.int64)
    coords_rev = []
    for dim in reversed(target.src_root_shape):
        coords_rev.append(rem % dim)
        rem = rem // dim
    coords = list(reversed(coords_rev))
    valid = torch.ones(indices.numel(), dtype=torch.bool)
    dst_offsets = torch.full(
        (indices.numel(),), target.dst_base, dtype=torch.int64
    )
    mapped_axes = set(target.axis_map)
    for view_dim, axis in enumerate(target.axis_map):
        loc = coords[axis] - target.src_starts[axis]
        valid &= (loc >= 0) & (loc < target.src_view_shape[view_dim])
        dst_offsets = dst_offsets + loc * target.dst_strides[view_dim]
    for axis in range(len(target.src_root_shape)):
        if axis not in mapped_axes:
            valid &= coords[axis] == target.src_starts[axis]
    positions = torch.nonzero(valid, as_tuple=False).squeeze(1)
    return dst_offsets[valid], positions


def _apply_direct_tensor(
    params: dict[str, torch.nn.Parameter],
    recording: Recording,
    spec: TensorSpec,
    payload: torch.Tensor,
    expected_device: torch.device,
    result: ApplyResult,
) -> None:
    source_name = recording.manifest[spec.tensor_id].hf_name
    if source_name in recording.non_direct_names:
        raise StreamError(
            f"tensor {spec.tensor_id} ({spec.name!r}) is not direct-writable; "
            "receiving DELTA is invalid"
        )
    # A rank with no local SliceTarget for this tensor still validates the
    # payload (bitmap tail/popcount/value count) while consuming the stream.
    indices, values = _decode_delta_spec(payload, spec, expected_device)
    targets = recording.targets_by_tensor_id.get(spec.tensor_id, ())
    for target in targets:
        param = params.get(target.param_name)
        if param is None:
            raise LayoutError(
                f"parameter {target.param_name!r} disappeared"
            )
        dst_offsets, positions = _map_changed_indices(target, indices)
        if positions.numel() == 0:
            continue
        if spec.dtype != str(target.dtype):
            raise StreamError(
                f"tensor {spec.tensor_id} dtype {spec.dtype} != target "
                f"{target.dtype}"
            )
        with torch.no_grad():
            flat = param.data.view(-1)
            flat.index_copy_(
                0,
                dst_offsets.to(device=flat.device),
                values[positions].to(
                    device=flat.device, dtype=param.dtype
                ),
            )
        result.direct_ops += 1
        result.direct_elements += int(positions.numel())


def _normalize_plan(
    recording: Recording,
    control: Optional[RoundControl],
    plan,
) -> tuple[Optional[RoundControl], Optional[tuple[TensorEncoding, ...]]]:
    if control is None and isinstance(plan, RoundControl):
        control = plan
        plan = None
    encodings: Optional[tuple[TensorEncoding, ...]] = None
    if control is not None:
        if control.sync_mode is not SyncMode.DELTA:
            raise ProtocolError(
                f"apply_stream requires a DELTA control frame, got "
                f"{control.sync_mode.value}"
            )
        if not supports_delta(control.protocol_version):
            raise ProtocolError(
                f"protocol_version {control.protocol_version} cannot carry DELTA"
            )
        if control.table_epoch != recording.table_epoch:
            raise ProtocolError(
                f"table_epoch mismatch: control {control.table_epoch}, "
                f"recording {recording.table_epoch}"
            )
        if control.manifest_digest != recording.manifest_digest:
            raise ProtocolError(
                "manifest digest mismatch: control "
                f"{control.manifest_digest}, recording {recording.manifest_digest}"
            )
        if control.manifest:
            dig = manifest_digest(control.manifest)
            if dig != recording.manifest_digest:
                raise ProtocolError(
                    "control manifest digest mismatch: "
                    f"{dig} != {recording.manifest_digest}"
                )
        encodings = control.plan_encodings()
        if control.tensor_count and control.tensor_count != len(encodings):
            raise ProtocolError(
                f"plan tensor_count {control.tensor_count} != plan bytes "
                f"{len(encodings)}"
            )
    if plan is not None:
        if isinstance(plan, Plan):
            if plan.table_epoch != recording.table_epoch:
                raise ProtocolError(
                    f"plan table_epoch {plan.table_epoch} != recording "
                    f"{recording.table_epoch}"
                )
            encodings = tuple(plan.encodings)
        elif isinstance(plan, (bytes, bytearray)):
            encodings = tuple(TensorEncoding(int(v)) for v in plan)
        else:
            encodings = tuple(
                enc if isinstance(enc, TensorEncoding) else TensorEncoding(int(enc))
                for enc in plan
            )
    if encodings is not None and len(encodings) != len(recording.manifest):
        raise ProtocolError(
            f"plan length {len(encodings)} != manifest length "
            f"{len(recording.manifest)}"
        )
    return control, encodings


def apply_stream(
    model: torch.nn.Module,
    frames: Iterable[tuple[torch.Tensor, MetaFrame]],
    recording: Recording,
    *,
    control: Optional[RoundControl] = None,
    plan=None,
    expected_device: str | torch.device | None = None,
    audit_loader: Optional[Callable[[torch.nn.Module], None]] = None,
    audit_freq: int = 0,
    audit_round: Optional[int] = None,
) -> ApplyResult:
    """Apply one delta frame stream and run required post-load hooks.

    ``frames`` yields ``(payload, MetaFrame)`` with payloads on
    ``expected_device`` (injected in CPU tests; defaults to the recording's
    device).  Direct DELTA tensors are written in place; FULL/dependency
    tensors are yielded to ``model.load_weights`` in stream order.  After the
    end frame and all writes, ``model.post_load_weights()`` is called once if
    present, then the device stream is synchronized before the receive buffers
    are released.
    """
    expected = (
        torch.device(expected_device)
        if expected_device is not None
        else recording.expected_device
    )
    control, encodings = _normalize_plan(recording, control, plan)
    if encodings is None:
        raise ValueError(
            "apply_stream requires a RoundControl, plan encodings, or M-A Plan"
        )
    params = _validate_layout(model, recording)
    result = ApplyResult()
    seen_ids: set[int] = set()
    frame_iter = iter(frames)

    def check_spec(spec: TensorSpec):
        if spec.tensor_id is None:
            raise StreamError(
                f"legacy spec {spec.name!r} has no tensor_id in delta stream"
            )
        if not 0 <= spec.tensor_id < len(encodings):
            raise ProtocolError(f"tensor_id {spec.tensor_id} out of range")
        if spec.tensor_id in seen_ids:
            raise StreamError(f"duplicate tensor_id {spec.tensor_id} in stream")
        expected_encoding = encodings[spec.tensor_id]
        if spec.encoding is not expected_encoding:
            raise ProtocolError(
                f"tensor {spec.tensor_id} encoding {spec.encoding} != plan "
                f"{expected_encoding}"
            )
        expected_name = recording.manifest[spec.tensor_id].hf_name
        if spec.name != expected_name:
            raise ProtocolError(
                f"tensor {spec.tensor_id} name {spec.name!r} != manifest "
                f"{expected_name!r}"
            )
        seen_ids.add(spec.tensor_id)

    def handle_frame(payload: torch.Tensor, meta: MetaFrame):
        validate_frame_meta(
            meta,
            expected_attempt_id=control.attempt_id if control is not None else None,
            expected_table_epoch=recording.table_epoch,
            expected_sync_mode=SyncMode.DELTA,
        )
        if meta.sync_mode is not SyncMode.DELTA:
            raise ProtocolError("apply_stream received a non-DELTA frame")
        if meta.protocol_version < 2:
            raise ProtocolError(
                f"protocol_version {meta.protocol_version} cannot carry DELTA"
            )
        full_items = []
        for spec in meta.tensor_specs:
            check_spec(spec)
            if spec.encoding is TensorEncoding.SKIP:
                result.skipped_tensors += 1
                continue
            if spec.encoding is TensorEncoding.DELTA:
                _apply_direct_tensor(
                    params, recording, spec, payload, expected, result
                )
            elif spec.encoding is TensorEncoding.FULL:
                tensor = _decode_full_spec(payload, spec, expected)
                result.loader_tensors += 1
                full_items.append((spec.name, tensor))
            else:
                raise ProtocolError(f"unknown spec encoding {spec.encoding}")
        return full_items

    has_full = any(enc is TensorEncoding.FULL for enc in encodings)
    if has_full:
        if not hasattr(model, "load_weights"):
            raise StreamError("model has no load_weights for FULL tensors")

        def loader_generator():
            for payload, meta in frame_iter:
                full_items = handle_frame(payload, meta)
                for item in full_items:
                    yield item
                if meta.is_end:
                    result.end_seen = True
                    break

        model.load_weights(loader_generator())
        if not result.end_seen:
            raise StreamError(
                "model.load_weights returned before the end frame"
            )
    else:
        for payload, meta in frame_iter:
            full_items = handle_frame(payload, meta)
            if full_items:
                raise StreamError(
                    "FULL tensor encountered in a direct-only plan"
                )
            if meta.is_end:
                result.end_seen = True
                break
        if not result.end_seen:
            raise StreamError("delta stream ended without an end frame")

    expected_ids = {
        tid for tid, enc in enumerate(encodings) if enc is not TensorEncoding.SKIP
    }
    missing = expected_ids - seen_ids
    extra = seen_ids - expected_ids
    if missing or extra:
        raise StreamError(
            f"plan/stream tensor mismatch: missing={sorted(missing)} "
            f"extra={sorted(extra)}"
        )

    post_load = getattr(model, "post_load_weights", None)
    if callable(post_load):
        post_load()
        result.post_load_weights_called = True

    if expected.type == "cuda":
        torch.cuda.current_stream(expected).synchronize()

    audit_due = audit_loader is not None
    if audit_freq and audit_round is not None:
        audit_due = should_run_audit(audit_freq, audit_round)
    if audit_due:
        if audit_loader is None:
            raise StreamError(
                "audit_freq requested an audit but no full loader was provided"
            )
        result.audit = audit_model(model, audit_loader)
    return result


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


def _snapshot_tensors(model: torch.nn.Module) -> dict[str, tuple[torch.dtype, tuple[int, ...], torch.Tensor]]:
    snapshot = {}
    for name, param in model.named_parameters():
        raw = param.detach().cpu().contiguous().reshape(-1).view(torch.uint8).clone()
        snapshot[name] = (param.dtype, tuple(param.shape), raw)
    for name, buf in model.named_buffers():
        raw = buf.detach().cpu().contiguous().reshape(-1).view(torch.uint8).clone()
        snapshot[f"buffer:{name}"] = (buf.dtype, tuple(buf.shape), raw)
    return snapshot


def should_run_audit(audit_freq: int, round_number: int) -> bool:
    """Whether ``audit_freq`` triggers an audit on this round number."""
    if audit_freq <= 0:
        return False
    return round_number % audit_freq == 0


def audit_model(
    model: torch.nn.Module,
    full_loader: Callable[[torch.nn.Module], None],
) -> AuditResult:
    """Snapshot parameters+buffers to host, replay full load, compare bytes."""
    snapshot = _snapshot_tensors(model)
    full_loader(model)
    checked_bytes = 0
    for key, (dtype, shape, expected_raw) in snapshot.items():
        if key.startswith("buffer:"):
            name = key[len("buffer:") :]
            tensor = dict(model.named_buffers()).get(name)
        else:
            name = key
            tensor = dict(model.named_parameters()).get(name)
        if tensor is None or tensor.dtype != dtype or tuple(tensor.shape) != shape:
            return AuditResult(
                ok=False,
                mismatch=AuditMismatch(name, 0, -1, -1),
                checked_tensors=0,
                checked_bytes=checked_bytes,
            )
        actual_raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        if actual_raw.numel() != expected_raw.numel():
            return AuditResult(
                ok=False,
                mismatch=AuditMismatch(name, 0, -1, -1),
                checked_tensors=0,
                checked_bytes=checked_bytes,
            )
        diff = actual_raw != expected_raw
        if bool(diff.any()):
            offset = int(torch.nonzero(diff, as_tuple=False).flatten()[0].item())
            return AuditResult(
                ok=False,
                mismatch=AuditMismatch(
                    name,
                    offset,
                    int(expected_raw[offset].item()),
                    int(actual_raw[offset].item()),
                ),
                checked_tensors=0,
                checked_bytes=checked_bytes,
            )
        checked_bytes += int(expected_raw.numel())
    return AuditResult(
        ok=True,
        mismatch=None,
        checked_tensors=len(snapshot),
        checked_bytes=checked_bytes,
    )
