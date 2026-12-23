"""Receiver-side recording and delta application for SGLang-style loaders.

Full rounds are loaded through the model's original ``load_weights`` under a
``TorchDispatchMode`` recorder.  Pure affine ``copy_`` slices from an HF source
tensor to a parameter storage become ``SliceTarget`` entries; other reads of an
HF source mark it non-direct (and group multiple sources read by one op).
Every write to a parameter storage is monitored, so a copy followed by an
in-place rewrite exits the direct-write set.  Delta rounds apply direct writes
under ``torch.no_grad()`` through ``param.data`` and feed any FULL/dependency
tensors to the original loader in one pass.  Post-load semantics match full
loading: ``record_full_load`` records whether ``model.load_weights`` calls
``post_load_weights`` internally (``load_calls_post_load``); a delta round that
ran ``load_weights`` makes no extra call, while a pure-direct round calls it
once iff the recorded full load did (M2).  Full-round rules are converted to
:class:`coda.delta_sync.receiver_rules.ReceiverRules` for the training side.
"""

from __future__ import annotations

import logging
import math
import os
import time
import weakref
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Sequence

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from coda.delta_sync import bitmap
from coda.delta_sync.plan import Plan
from coda.delta_sync.types import TensorEncoding, is_delta
from coda.delta_sync.timing import precise_timing_enabled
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
    RoundIdentity,
    validate_frame_identity,
    validate_frame_meta,
    validate_round_identity,
    validate_frame_tensor_specs,
    validate_manifest_entries,
    PROTOCOL_VERSION,
    index_width,
)


logger = logging.getLogger(__name__)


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
    param_storage_ptr: int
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
    load_calls_post_load: bool = False
    protocol_version: int = 0
    base_version: int | None = None
    target_version: int | None = None
    group_epoch: int | None = None

    def receiver_rules(self):
        """Serializable receiver rules for the training-side table builder."""
        from coda.delta_sync.receiver_rules import ReceiverRules

        names_to_ids = self.source_tensor_ids
        non_direct_ids = sorted(
            names_to_ids[name]
            for name in self.non_direct_names
            if name in names_to_ids
        )
        group_ids = []
        for group in self.dependency_groups:
            ids = tuple(
                sorted(
                    names_to_ids[name]
                    for name in group
                    if name in names_to_ids
                )
            )
            if ids:
                group_ids.append(ids)
        unconsumed_ids = sorted(
            names_to_ids[name]
            for name in self.unconsumed_sources
            if name in names_to_ids
        )
        return ReceiverRules(
            manifest_digest=self.manifest_digest,
            non_direct_tensor_ids=tuple(non_direct_ids),
            dependency_groups=tuple(sorted(set(group_ids))),
            unconsumed_tensor_ids=tuple(unconsumed_ids),
        )


def normalize_device(device) -> torch.device:
    """Resolve a CUDA device without index to the current CUDA device index."""
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
    return resolved


def _env_bool(name: str, default: bool) -> Optional[bool]:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    return None


def _is_deepseek_v4_model(model: torch.nn.Module) -> bool:
    config = getattr(model, "config", None)
    model_type = str(getattr(config, "model_type", "") or "").lower()
    if "deepseek_v4" in model_type or "deepseekv4" in model_type:
        return True
    archs = getattr(config, "architectures", ()) or ()
    if any("deepseekv4" in str(arch).lower() for arch in archs):
        return True
    return "deepseekv4" in type(model).__name__.lower()


def _derived_cache_errors(model: torch.nn.Module) -> list[str]:
    errors: list[str] = []
    try:
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )
    except Exception:
        _unsupported_derived_weight_cache_error = None
    if callable(_unsupported_derived_weight_cache_error):
        try:
            reason = _unsupported_derived_weight_cache_error(model)
        except Exception as exc:  # pragma: no cover - defensive
            reason = f"derived cache check raised {type(exc).__name__}: {exc}"
        if reason:
            errors.append(f"derived weight cache: {reason}")
    for name, module in model.named_modules():
        for attr in (
            "_hc_attn_tf32_parts",
            "_hc_ffn_tf32_parts",
            "_hc_attn_bf16_parts",
            "_hc_ffn_bf16_parts",
        ):
            if getattr(module, attr, None) is not None:
                errors.append(
                    f"derived weight cache: module {name or '<root>'} has {attr}"
                )
                break
        reason = getattr(module, "_derived_weight_cache_error", None)
        if reason is not None:
            errors.append(
                f"derived weight cache: module {name or '<root>'} reports {reason}"
            )
    return errors


def _dsv4_receiver_errors(model: torch.nn.Module) -> list[str]:
    errors: list[str] = []
    required_env = (
        ("SGLANG_DSV4_FP4_EXPERTS", False, True),
        ("SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED", False, False),
        ("SGLANG_OPT_FUSE_WQA_WKV", False, True),
        ("SGLANG_OPT_FP8_WO_A_GEMM", False, True),
        ("SGLANG_OPT_DEEPGEMM_HC_PRENORM", False, True),
        ("SGLANG_OPT_USE_TILELANG_MHC_PRE", False, True),
    )
    for name, required, default in required_env:
        actual = _env_bool(name, default)
        if actual is None or actual is not required:
            errors.append(
                f"env {name}={os.environ.get(name)!r} (effective {actual}) "
                f"must be {'1' if required else '0'} for direct writes"
            )
    found_moe = 0
    for name, module in model.named_modules():
        if not (hasattr(module, "w13_weight") or hasattr(module, "w2_weight")):
            continue
        found_moe += 1
        label = name or "<root>"
        quant_method = getattr(module, "quant_method", None)
        if (
            quant_method is None
            or type(quant_method).__name__ != "UnquantizedFusedMoEMethod"
        ):
            errors.append(
                f"backend: module {label} quant_method="
                f"{type(quant_method).__name__ if quant_method is not None else None} "
                "is not UnquantizedFusedMoEMethod"
            )
        if getattr(module, "quant_config", None) is not None:
            errors.append(
                f"backend: module {label} has quant_config="
                f"{type(getattr(module, 'quant_config')).__name__}"
            )
        for attr in (
            "use_flashinfer_trtllm_moe",
            "use_deep_gemm",
            "use_flashinfer_mxfp4_moe",
        ):
            if bool(getattr(module, attr, False)):
                errors.append(f"backend: module {label} has {attr}=True")
        if quant_method is not None:
            for attr in (
                "use_flashinfer_cutlass",
                "use_flashinfer_trtllm_moe",
                "use_deep_gemm",
                "w13_swiglu_interleaved",
                "load_up_proj_weight_first",
            ):
                if bool(getattr(quant_method, attr, False)):
                    errors.append(
                        f"backend: module {label} quant_method has {attr}=True"
                    )
        weight_loader = getattr(module, "weight_load_method", None) or quant_method
        if weight_loader is not None and bool(
            getattr(weight_loader, "load_up_proj_weight_first", False)
        ):
            errors.append(
                f"backend: module {label} weight loader has "
                "load_up_proj_weight_first=True"
            )
        runner_backend = getattr(module, "runner_backend", None)
        logger.info(
            "receiver preflight DSv4 MoE module %s: runner_backend=%r "
            "quant_method=%s",
            label,
            runner_backend,
            type(quant_method).__name__ if quant_method is not None else None,
        )
        if runner_backend is None:
            errors.append(
                f"backend: module {label} runner_backend is unresolved"
            )
        else:
            backend_name = str(runner_backend).lower()
            if "triton" not in backend_name:
                errors.append(
                    f"backend: module {label} runner_backend={runner_backend!r} "
                    "is not Triton"
                )
        # Note: moe_runner_config.gate_up_interleaved is a runner flag (True by
        # default), not evidence that weights were permuted; the actual layout
        # mutation is tracked by quant_method.w13_swiglu_interleaved and the
        # SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED env check above.
    if found_moe == 0:
        errors.append("backend: no FusedMoE modules with w13_weight/w2_weight found")
    return errors


def _env_backend_preflight_errors(model: torch.nn.Module) -> tuple[str, ...]:
    """Env/backend checks are startup-static and cached on the model."""
    cached = getattr(model, "_coda_env_backend_preflight_errors", None)
    if cached is not None:
        return tuple(cached)
    errors: list[str] = []
    if _is_deepseek_v4_model(model):
        errors.extend(_dsv4_receiver_errors(model))
    result = tuple(dict.fromkeys(errors))
    try:
        setattr(model, "_coda_env_backend_preflight_errors", result)
    except (AttributeError, TypeError):
        pass
    return result


def preflight_receiver(
    model: torch.nn.Module,
    *,
    expected_device: str | torch.device | None = None,
) -> tuple[str, ...]:
    """Return reasons why direct writes must be disabled (static FULL fallback).

    Checks DSv4.1 backend/env layout assumptions (cached) and derived-weight
    caches (re-checked every round, since caches may be built lazily during a
    forward after the full recording round).  CPU payloads are rejected
    separately when source tensors are observed.
    """
    errors: list[str] = []
    errors.extend(_derived_cache_errors(model))
    errors.extend(_env_backend_preflight_errors(model))
    if expected_device is not None:
        expected = normalize_device(expected_device)
        if expected.type == "cpu":
            logger.debug("receiver preflight running with CPU expected device")
    return tuple(dict.fromkeys(errors))


def _receiver_preflight_errors(
    model: torch.nn.Module,
    expected_device: str | torch.device | None = None,
) -> tuple[str, ...]:
    return preflight_receiver(model, expected_device=expected_device)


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


def _grid_strides_and_sizes(numel: int, strides: Iterable[int]):
    """Common stride grid with divisibility chain; None if incompatible."""
    unique = sorted({1, *(int(s) for s in strides if int(s) > 0)})
    if unique[0] != 1:
        return None
    sizes = []
    for index, stride in enumerate(unique):
        next_stride = unique[index + 1] if index + 1 < len(unique) else numel
        if next_stride % stride != 0:
            return None
        size = next_stride // stride
        if size <= 0:
            return None
        sizes.append(size)
    product = 1
    for size in sizes:
        product *= size
    if product != numel:
        return None
    return unique, sizes


def _target_grid_box(target: SliceTarget, strides, sizes):
    if target.dst_base < 0:
        return None
    ranges = [
        ((target.dst_base // stride) % size, 1)
        for stride, size in zip(strides, sizes)
    ]
    seen_axes: set[int] = set()
    for dim, stride in zip(target.src_view_shape, target.dst_strides):
        if dim == 1:
            continue
        if dim == 0:
            continue
        if stride <= 0 or stride not in strides:
            return None
        axis = strides.index(stride)
        if axis in seen_axes:
            return None
        seen_axes.add(axis)
        start = (target.dst_base // stride) % sizes[axis]
        if start + dim > sizes[axis]:
            return None
        ranges[axis] = (start, dim)
    return ranges


def _decompose_fill_boxes(
    base: int, length: int, strides, sizes
) -> list[list[tuple[int, int]]]:
    """Split a contiguous storage interval into grid-aligned boxes."""
    if length <= 0:
        return []
    if len(strides) == 1:
        return [[(base % sizes[0], length)]]
    block = strides[-1]
    size_last = sizes[-1]
    lower_strides = strides[:-1]
    lower_sizes = sizes[:-1]
    lower_total = block  # product(lower_sizes) == block
    boxes: list[list[tuple[int, int]]] = []
    remaining = length
    cursor = base
    lower = cursor % lower_total
    if lower != 0:
        head = min(remaining, lower_total - lower)
        last_digit = (cursor // block) % size_last
        for box in _decompose_fill_boxes(lower, head, lower_strides, lower_sizes):
            boxes.append(box + [(last_digit, 1)])
        cursor += head
        remaining -= head
    if remaining <= 0:
        return boxes
    last_digit = (cursor // block) % size_last
    blocks = remaining // block
    if blocks:
        boxes.append(
            [(0, size) for size in lower_sizes] + [(last_digit, blocks)]
        )
        cursor += blocks * block
        remaining -= blocks * block
    if remaining:
        last_digit = (cursor // block) % size_last
        for box in _decompose_fill_boxes(0, remaining, lower_strides, lower_sizes):
            boxes.append(box + [(last_digit, 1)])
    return boxes


def _grid_exact_cover(boxes, sizes, axis: int = 0) -> bool:
    """Recursive slab exact cover: no overlap and no gap over [0, sizes)."""
    if not boxes:
        return False
    if axis == len(sizes) - 1:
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
        active = [
            box
            for box in boxes
            if box[axis][0] <= left and right <= box[axis][0] + box[axis][1]
        ]
        if not active:
            return False
        if not _grid_exact_cover(active, sizes, axis + 1):
            return False
    return True


def _box_union_volume(boxes, sizes, axis: int = 0) -> int:
    """Exact union volume of axis-aligned boxes (no element expansion)."""
    if not boxes:
        return 0
    if axis == len(sizes) - 1:
        intervals = sorted(
            (box[axis][0], box[axis][0] + box[axis][1]) for box in boxes
        )
        total = 0
        cur_start = cur_end = None
        for start, end in intervals:
            if cur_start is None:
                cur_start, cur_end = start, end
            elif start <= cur_end:
                cur_end = max(cur_end, end)
            else:
                total += cur_end - cur_start
                cur_start, cur_end = start, end
        if cur_start is not None:
            total += cur_end - cur_start
        return total
    boundaries = {0, sizes[axis]}
    for box in boxes:
        start, length = box[axis]
        boundaries.add(start)
        boundaries.add(start + length)
    bounds = sorted(boundaries)
    total = 0
    for left, right in zip(bounds, bounds[1:]):
        if right <= left:
            continue
        active = [
            box
            for box in boxes
            if box[axis][0] <= left and right <= box[axis][0] + box[axis][1]
        ]
        if active:
            total += (right - left) * _box_union_volume(
                active, sizes, axis + 1
            )
    return total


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
    "split_with_sizes",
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
        force_all_non_direct_reason: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.manifest = tuple(manifest)
        self.table_epoch = table_epoch
        self.static_excluded = frozenset(static_excluded)
        self.force_all_non_direct_reason = force_all_non_direct_reason
        self.expected_device = normalize_device(expected_device)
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
        self._source_refs: dict[tuple[int, int], weakref.ref] = {}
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
        if normalize_device(tensor.device) != self.expected_device:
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
        key = _storage_key(tensor)
        self._source_by_name[name] = info
        self._source_by_storage[key] = info
        self._source_refs[key] = weakref.ref(tensor)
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

    def _source_for_tensor(self, tensor: torch.Tensor) -> Optional[SourceInfo]:
        key = _storage_key(tensor)
        info = self._source_by_storage.get(key)
        if info is None:
            return None
        ref = self._source_refs.get(key)
        if ref is None:
            self._source_by_storage.pop(key, None)
            return None
        obj = ref()
        if obj is None or _storage_key(obj) != key:
            # Storage address was freed and possibly reused by a derived tensor.
            self._source_by_storage.pop(key, None)
            self._source_refs.pop(key, None)
            return None
        return info

    def _source_names_in(self, args, kwargs) -> list[str]:
        names: list[str] = []
        for value in (args, kwargs or {}):
            for tensor in _iter_tensors(value):
                info = self._source_for_tensor(tensor)
                if info is not None and info.name not in names:
                    names.append(info.name)
        return names

    def _handle_copy(self, dst: torch.Tensor, src: torch.Tensor) -> None:
        dst_params = self._params_for(dst)
        src_info = self._source_for_tensor(src)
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
            param_storage_ptr=param.untyped_storage().data_ptr(),
            layout_epoch=self.table_epoch,
        )

    def _handle_fill(self, dst: torch.Tensor, value) -> None:
        param_list = self._params_for(dst)
        if not param_list:
            src_info = self._source_for_tensor(dst)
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
    def _validate_param_targets(
        self, param_name: str, param: torch.Tensor
    ) -> tuple[bool, list[SliceTarget], str | None]:
        targets = self._targets_by_param.get(param_name, [])
        fills = self._fills_by_param.get(param_name, [])
        if not targets:
            return False, [], None
        if param_name in self._non_direct_params:
            return False, [], "parameter marked non-direct by a prior write"
        if not param.is_contiguous():
            return False, [], "parameter is not contiguous"
        for target in targets:
            if target.dtype != param.dtype:
                return False, [], "target dtype mismatch"
        numel = param.numel()
        all_strides: set[int] = {1}
        for target in targets:
            max_offset = target.dst_base
            for dim, stride in zip(target.src_view_shape, target.dst_strides):
                if dim > 1:
                    if stride <= 0:
                        return False, [], "non-positive target stride"
                    all_strides.add(stride)
                if dim > 0:
                    max_offset += (dim - 1) * max(stride, 0)
            if target.dst_base < 0 or max_offset >= numel:
                return False, [], "target destination outside parameter"
        grid = _grid_strides_and_sizes(numel, all_strides)
        if grid is None:
            return False, [], "parameter target strides do not form a grid"
        strides, sizes = grid
        boxes = []
        for target in targets:
            box = _target_grid_box(target, strides, sizes)
            if box is None:
                return False, [], "target destination is not an affine grid box"
            boxes.append(box)
        for start, length, _value in fills:
            if start < 0 or start + length > numel:
                return False, [], "fill outside parameter"
            boxes.extend(
                _decompose_fill_boxes(start, length, strides, sizes)
            )
        volume = sum(math.prod(t.src_view_shape) for t in targets) + sum(
            length for _start, length, _value in fills
        )
        if volume != numel:
            return False, [], "parameter storage not fully covered"
        if not _grid_exact_cover(boxes, sizes):
            return False, [], "overlapping target writes or uncovered gaps"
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
        if self.force_all_non_direct_reason:
            for entry in manifest:
                if entry.hf_name not in self.static_excluded:
                    self._non_direct_names.add(entry.hf_name)
            invalid_reasons.append(
                f"receiver preflight disabled direct writes: "
                f"{self.force_all_non_direct_reason}"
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
            source_numel = math.prod(info.shape)
            source_targets = [
                t for t in all_targets if t.source_name == source_name
            ]
            if not source_targets:
                if source_name not in self._non_direct_names:
                    unconsumed_source_elements[source_name] = source_numel
                continue
            boxes = []
            for target in source_targets:
                ranges = []
                for axis in range(len(info.shape)):
                    view_dim = None
                    for vd, mapped_axis in enumerate(target.axis_map):
                        if mapped_axis == axis:
                            view_dim = vd
                            break
                    if view_dim is None:
                        ranges.append((target.src_starts[axis], 1))
                    else:
                        ranges.append(
                            (
                                target.src_starts[axis],
                                target.src_view_shape[view_dim],
                            )
                        )
                boxes.append(ranges)
            covered = _box_union_volume(boxes, tuple(info.shape))
            uncovered = source_numel - covered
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


class _PostLoadCounter:
    """Wrap ``model.post_load_weights`` to count calls during one round."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.original = getattr(model, "post_load_weights", None)
        self.callable = callable(self.original)
        self._had_instance = "post_load_weights" in getattr(model, "__dict__", {})
        self.count = 0
        self._wrapped = None

    def _wrapped_call(self, *args, **kwargs):
        self.count += 1
        return self.original(*args, **kwargs)

    def __enter__(self):
        if self.callable:
            self._wrapped = self._wrapped_call
            setattr(self.model, "post_load_weights", self._wrapped)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.callable:
            if self._had_instance:
                setattr(self.model, "post_load_weights", self.original)
            else:
                try:
                    delattr(self.model, "post_load_weights")
                except AttributeError:
                    pass
        return False

    def call(self):
        if not self.callable:
            return None
        return self._wrapped_call()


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
    preflight_errors = _receiver_preflight_errors(model, expected_device)
    if preflight_errors:
        logger.warning(
            "receiver preflight disabled direct writes (static FULL fallback): %s",
            "; ".join(preflight_errors),
        )
    recorder = LoadRecorder(
        model,
        manifest,
        table_epoch=table_epoch,
        static_excluded=static_excluded,
        expected_device=expected_device,
        force_all_non_direct_reason=(
            "; ".join(preflight_errors) if preflight_errors else None
        ),
    )

    def observed_iter():
        expected = normalize_device(expected_device)
        for name, tensor in named_tensors:
            if (
                expected.type != "cpu"
                and normalize_device(tensor.device).type == "cpu"
            ):
                raise RecordingError(
                    f"preflight CPU payload for {name!r}: source is on "
                    f"{tensor.device}, expected {expected}"
                )
            recorder.observe_source(name, tensor)
            yield (name, tensor)

    with _PostLoadCounter(model) as post_counter:
        with recorder:
            model.load_weights(observed_iter())
    recording = recorder.finish()
    recording.load_calls_post_load = post_counter.count > 0
    return recording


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
    post_load_weights_calls: int = 0
    delta_seconds: float = 0.0
    audit: Optional[AuditResult] = None


def _check_device(tensor: torch.Tensor, expected_device: torch.device, what: str) -> None:
    if normalize_device(tensor.device) != normalize_device(expected_device):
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


DELTA_TILE_BITS = 1 << 20


def _decode_delta_spec(
    payload: torch.Tensor, spec: TensorSpec, expected_device: torch.device
):
    """Validate a DELTA payload and return its packed bitmap view and values.

    Validation uses one device accumulation plus a single host read for
    ``(popcount, tail_ok)``; callers compact changed indices with fixed
    capacity in device memory.
    """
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
    packed = payload[spec.bitmap_offset:bitmap_end]
    popcount, tail_ok = bitmap.popcount_and_tail_ok(packed, bit_length)
    if not tail_ok:
        raise StreamError(f"{spec.name!r}: non-zero bitmap tail padding")
    if popcount != spec.value_count:
        raise StreamError(
            f"{spec.name!r}: bitmap popcount {popcount} != value_count "
            f"{spec.value_count}"
        )
    values_bytes = payload[spec.value_offset:value_end].clone()
    values = values_bytes.view(dtype)
    if values.numel() != spec.value_count:
        raise StreamError(f"{spec.name!r}: value bytes do not match value_count")
    return packed, values


def _decode_index_spec(
    payload: torch.Tensor, spec: TensorSpec, expected_device: torch.device
):
    """Validate a DELTA_INDEX payload and return its int64 indices and values.

    Positions are a dense little-endian int32/int64 list followed by values.
    Validation accumulates on device and performs one host read.
    """
    _check_device(payload, expected_device, f"payload for {spec.name!r}")
    dtype = str_to_dtype(spec.dtype)
    elem_size = torch.empty((), dtype=dtype).element_size()
    numel = spec.bit_length
    width = index_width(numel)
    idx_dtype = torch.int32 if width == 4 else torch.int64
    if spec.bitmap_offset < 0 or spec.value_offset < 0:
        raise StreamError(f"{spec.name!r}: negative payload offsets")
    index_end = spec.bitmap_offset + spec.value_count * width
    value_end = spec.value_offset + spec.value_count * elem_size
    if value_end > payload.numel() or index_end > payload.numel():
        raise StreamError(f"{spec.name!r}: payload bounds exceed frame bytes")
    if spec.value_offset < index_end:
        raise StreamError(f"{spec.name!r}: value offsets overlap index bytes")
    indices = payload[spec.bitmap_offset:index_end].clone().view(idx_dtype).to(torch.int64)
    if indices.numel() != spec.value_count:
        raise StreamError(f"{spec.name!r}: index bytes do not match value_count")
    values_bytes = payload[spec.value_offset:value_end].clone()
    values = values_bytes.view(dtype)
    if values.numel() != spec.value_count:
        raise StreamError(f"{spec.name!r}: value bytes do not match value_count")
    if spec.value_count > 0:
        bad = (indices < 0) | (indices >= numel)
        if spec.value_count > 1:
            bad = torch.cat([bad, ~(indices[1:] > indices[:-1])])
        if int(bad.sum(dtype=torch.int64).item()) != 0:
            raise StreamError(
                f"{spec.name!r}: invalid index list (out-of-range or non-increasing) for {numel}"
            )
    return indices, values


def _compact_changed_indices_reference(
    packed: torch.Tensor,
    bit_length: int,
    value_count: int,
    *,
    tile_bits: int | None = None,
) -> torch.Tensor:
    """Pure-PyTorch reference: compact changed HF indices tile by tile."""
    if tile_bits is None:
        tile_bits = DELTA_TILE_BITS
    if tile_bits <= 0:
        raise ValueError("tile_bits must be positive")
    device = packed.device
    if value_count == 0:
        return torch.empty(0, dtype=torch.int64, device=device)
    ranges = []
    position = 0
    while position < bit_length:
        chunk = min(tile_bits, bit_length - position)
        ranges.append((position, chunk))
        position += chunk
    counts = torch.stack(
        [
            bitmap.popcount_device(
                bitmap.extract_bits(packed, pos, chunk), chunk
            )
            for pos, chunk in ranges
        ]
    )
    offsets = torch.cumsum(counts, dim=0) - counts
    output = torch.empty(value_count + 1, dtype=torch.int64, device=device)
    dummy = value_count
    for (pos, chunk), offset in zip(ranges, offsets):
        tile = bitmap.extract_bits(packed, pos, chunk)
        mask = bitmap.unpack_bools(tile, chunk)
        prefix = torch.cumsum(mask.to(torch.int64), dim=0) - 1
        dest = torch.where(
            mask, prefix + offset, torch.full_like(prefix, dummy)
        )
        indices = torch.arange(
            pos, pos + chunk, dtype=torch.int64, device=device
        )
        output.scatter_(0, dest, indices)
    return output[:value_count]


def _compact_changed_indices(
    packed: torch.Tensor,
    bit_length: int,
    value_count: int,
    *,
    tile_bits: int | None = None,
) -> torch.Tensor:
    """Compact changed HF indices into a fixed ``value_count`` buffer on device.

    Uses the sender's single-launch Triton ``bitmap_to_indices_into`` (width 8)
    on CUDA; the byte-aligned packed view works for any ``bitmap_offset``.
    ``_decode_delta_spec`` validated ``popcount == value_count`` with a zero
    tail, so the kernel never exceeds ``value_count``.
    """
    from coda.delta_sync import kernels

    if (
        value_count > 0
        and packed.is_cuda
        and packed.dtype is torch.uint8
        and packed.is_contiguous()
        and kernels.triton_available()
    ):
        output = torch.empty(value_count, dtype=torch.int64, device=packed.device)
        kernels.bitmap_to_indices_into(
            packed, bit_length, value_count, output.view(torch.uint8), 8
        )
        return output
    return _compact_changed_indices_reference(
        packed, bit_length, value_count, tile_bits=tile_bits
    )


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
    """Map full changed HF indices to destination offsets + validity mask."""
    device = indices.device
    if indices.numel() == 0:
        return (
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.bool, device=device),
        )
    rem = indices.to(device=device, dtype=torch.int64)
    coords_rev = []
    for dim in reversed(target.src_root_shape):
        coords_rev.append(rem % dim)
        rem = rem // dim
    coords = list(reversed(coords_rev))
    valid = torch.ones(indices.numel(), dtype=torch.bool, device=device)
    dst_offsets = torch.full(
        (indices.numel(),), target.dst_base, dtype=torch.int64, device=device
    )
    mapped_axes = set(target.axis_map)
    for view_dim, axis in enumerate(target.axis_map):
        loc = coords[axis] - target.src_starts[axis]
        valid &= (loc >= 0) & (loc < target.src_view_shape[view_dim])
        dst_offsets = dst_offsets + loc * target.dst_strides[view_dim]
    for axis in range(len(target.src_root_shape)):
        if axis not in mapped_axes:
            valid &= coords[axis] == target.src_starts[axis]
    return dst_offsets, valid


_BIT_VIEW_DTYPE = {
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
}


def _bit_view_dtype(dtype: torch.dtype) -> torch.dtype:
    try:
        return _BIT_VIEW_DTYPE[dtype]
    except KeyError as exc:
        raise ValueError(f"unsupported dtype for bit-preserving write: {dtype}") from exc


def _write_fixed_capacity(
    flat: torch.Tensor,
    dst_offsets: torch.Tensor,
    valid: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """Write valid (dst, value) pairs via fixed-capacity device compaction.

    All work stays on device: valid pairs are compacted into the first ``v``
    slots of a ``k + 1`` buffer with device prefix offsets; trailing slots are
    filled with a duplicate of the first valid pair (or a harmless old-value
    write to index 0 when ``v == 0``) so a fixed-length ``index_copy_`` is safe.
    """
    device = flat.device
    k = dst_offsets.numel()
    if k == 0:
        return torch.zeros((), dtype=torch.int64, device=device)
    raw_dtype = _bit_view_dtype(flat.dtype)
    flat_raw = flat.view(raw_dtype)
    dst_offsets = dst_offsets.to(device=device, dtype=torch.int64)
    valid = valid.to(device=device, dtype=torch.bool)
    vals_raw = values.reshape(-1).view(raw_dtype).to(device=device)
    valid_long = valid.to(torch.int64)
    count = valid_long.sum()
    buf_idx = torch.zeros(k + 1, dtype=torch.int64, device=device)
    buf_val = torch.empty(k + 1, dtype=raw_dtype, device=device)
    buf_val[0] = flat_raw[0]
    prefix = torch.cumsum(valid_long, dim=0) - 1
    dummy = torch.full_like(prefix, k)
    dest = torch.where(valid, prefix, dummy)
    buf_idx.scatter_(0, dest, dst_offsets)
    buf_val.scatter_(0, dest, vals_raw)
    positions = torch.arange(k, dtype=torch.int64, device=device)
    filled = positions < count
    final_idx = torch.where(
        filled, buf_idx[:k], buf_idx[0].expand(k)
    )
    final_val = torch.where(
        filled, buf_val[:k], buf_val[0].expand(k)
    )
    flat_raw.index_copy_(0, final_idx, final_val)
    return count


def _apply_direct_tensor(
    params: dict[str, torch.nn.Parameter],
    recording: Recording,
    spec: TensorSpec,
    payload: torch.Tensor,
    expected_device: torch.device,
    result: ApplyResult,
    element_acc: torch.Tensor,
) -> None:
    source_name = recording.manifest[spec.tensor_id].hf_name
    if source_name in recording.non_direct_names:
        raise StreamError(
            f"tensor {spec.tensor_id} ({spec.name!r}) is not direct-writable; "
            "receiving DELTA is invalid"
        )
    # A rank with no local SliceTarget for this tensor still validates the
    # payload while consuming the stream.
    if spec.encoding is TensorEncoding.DELTA_INDEX:
        hf_indices, values = _decode_index_spec(payload, spec, expected_device)
        packed = None
    else:
        packed, values = _decode_delta_spec(payload, spec, expected_device)
    targets = recording.targets_by_tensor_id.get(spec.tensor_id, ())
    for target in targets:
        if spec.dtype != str(target.dtype):
            raise StreamError(
                f"tensor {spec.tensor_id} dtype {spec.dtype} != target "
                f"{target.dtype}"
            )
        if target.param_name not in params:
            raise LayoutError(
                f"parameter {target.param_name!r} disappeared"
            )
    if not targets:
        return
    if packed is not None:
        hf_indices = _compact_changed_indices(
            packed, spec.bit_length, values.numel()
        )
    for target in targets:
        param = params[target.param_name]
        dst_offsets, valid = _map_changed_indices(target, hf_indices)
        with torch.no_grad():
            flat = param.data.view(-1)
            valid_count = _write_fixed_capacity(
                flat, dst_offsets, valid, values
            )
        result.direct_ops += 1
        element_acc.add_(
            valid_count.to(device=element_acc.device, dtype=torch.int64)
        )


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
        validate_round_identity(
            RoundIdentity.from_control(control),
            RoundIdentity(
                table_epoch=recording.table_epoch,
                manifest_digest=recording.manifest_digest,
            ),
            context="control",
            order=("table_epoch", "manifest_digest"),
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
) -> ApplyResult:
    """Apply one delta frame stream and run required post-load hooks.

    ``frames`` yields ``(payload, MetaFrame)`` with payloads on
    ``expected_device`` (injected in CPU tests; defaults to the recording's
    device).  Direct DELTA tensors are written in place; FULL/dependency
    tensors are yielded to ``model.load_weights`` in stream order.  After the
    end frame and all writes, post-load semantics match full loading: if this
    round called ``model.load_weights``, any internal ``post_load_weights`` is
    left as-is and no extra call is made; a pure-direct round calls it once iff
    the recorded full load called it internally (``load_calls_post_load``).
    The device stream is then synchronized before receive buffers are released.
    """
    expected = normalize_device(
        expected_device
        if expected_device is not None
        else recording.expected_device
    )
    control, encodings = _normalize_plan(recording, control, plan)
    if encodings is None:
        raise ValueError(
            "apply_stream requires a RoundControl, plan encodings, or M-A Plan"
        )
    preflight_errors = _receiver_preflight_errors(model, expected)
    if preflight_errors and any(is_delta(enc) for enc in encodings):
        raise DirectWriteError(
            "receiver preflight failed for direct delta writes: "
            + "; ".join(preflight_errors)
        )
    params = _validate_layout(model, recording)
    manifest_entries = list(recording.manifest)
    validate_manifest_entries(manifest_entries)
    manifest_by_id = {entry.tensor_id: entry for entry in manifest_entries}
    result = ApplyResult()
    delta_seconds = 0.0
    element_acc = torch.zeros((), dtype=torch.int64, device=expected)
    seen_ids: set[int] = set()
    last_tensor_id = -1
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
        if spec.tensor_id <= last_tensor_id:
            raise StreamError(
                f"tensor_id {spec.tensor_id} is out of manifest order after "
                f"{last_tensor_id}"
            )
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
        nonlocal last_tensor_id, delta_seconds
        validate_frame_identity(
            meta,
            RoundIdentity(
                attempt_id=control.attempt_id if control is not None else None,
                table_epoch=recording.table_epoch,
                sync_mode=SyncMode.DELTA,
            ),
        )
        if meta.sync_mode is not SyncMode.DELTA:
            raise ProtocolError("apply_stream received a non-DELTA frame")
        if meta.protocol_version < PROTOCOL_VERSION:
            raise ProtocolError(
                f"protocol_version {meta.protocol_version} cannot carry DELTA"
            )
        validate_frame_tensor_specs(
            meta, manifest_by_id, payload_numel=payload.numel()
        )
        full_items = []
        frame_had_delta = False
        for spec in meta.tensor_specs:
            check_spec(spec)
            last_tensor_id = spec.tensor_id
            if spec.encoding is TensorEncoding.SKIP:
                result.skipped_tensors += 1
                continue
            if is_delta(spec.encoding):
                frame_had_delta = True
                delta_start = time.perf_counter()
                _apply_direct_tensor(
                    params, recording, spec, payload, expected, result,
                    element_acc,
                )
                delta_seconds += time.perf_counter() - delta_start
            elif spec.encoding is TensorEncoding.FULL:
                tensor = _decode_full_spec(payload, spec, expected)
                result.loader_tensors += 1
                full_items.append((spec.name, tensor))
            else:
                raise ProtocolError(f"unknown spec encoding {spec.encoding}")
        if frame_had_delta and precise_timing_enabled():
            sync_start = time.perf_counter()
            if expected.type == "cuda":
                torch.cuda.synchronize(expected)
            delta_seconds += time.perf_counter() - sync_start
        return full_items

    has_full = any(enc is TensorEncoding.FULL for enc in encodings)
    with _PostLoadCounter(model) as post_counter:
        if has_full:
            if not hasattr(model, "load_weights"):
                raise StreamError(
                    "model has no load_weights for FULL tensors"
                )

            def loader_generator():
                for payload, meta in frame_iter:
                    full_items = handle_frame(payload, meta)
                    for item in full_items:
                        yield item
                    if full_items and precise_timing_enabled() and expected.type == "cuda":
                        torch.cuda.synchronize(expected)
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
            if recording.load_calls_post_load and post_counter.callable:
                post_counter.call()

        expected_ids = {
            tid
            for tid, enc in enumerate(encodings)
            if enc is not TensorEncoding.SKIP
        }
        missing = expected_ids - seen_ids
        extra = seen_ids - expected_ids
        if missing or extra:
            raise StreamError(
                f"plan/stream tensor mismatch: missing={sorted(missing)} "
                f"extra={sorted(extra)}"
            )
    result.direct_elements = int(element_acc.item())
    result.post_load_weights_calls = post_counter.count
    result.post_load_weights_called = post_counter.count > 0

    if expected.type == "cuda":
        sync_start = time.perf_counter()
        torch.cuda.current_stream(expected).synchronize()
        delta_seconds += time.perf_counter() - sync_start
    result.delta_seconds = float(delta_seconds)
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


def model_state_bytes(model: torch.nn.Module) -> int:
    """Total raw bytes of all parameters and buffers on this model."""
    total = 0
    for param in model.parameters():
        total += param.numel() * param.element_size()
    for buf in model.buffers():
        total += buf.numel() * buf.element_size()
    return total


def snapshot_model_state(model: torch.nn.Module):
    """Host byte snapshot of parameters and persistent buffers.

    Use with :func:`compare_model_state_bytes` to replay an on-machine check:
    snapshot after the delta round, run the same-version full load, then
    compare bitwise without wiring audit into the production sync path.
    """
    return _snapshot_tensors(model)


def compare_model_state_bytes(snapshot, model: torch.nn.Module) -> AuditResult:
    """Compare a :func:`snapshot_model_state` snapshot with ``model`` bytes."""
    checked_bytes = 0
    named_params = dict(model.named_parameters())
    named_buffers = dict(model.named_buffers())
    for key, (dtype, shape, expected_raw) in snapshot.items():
        if key.startswith("buffer:"):
            name = key[len("buffer:") :]
            tensor = named_buffers.get(name)
        else:
            name = key
            tensor = named_params.get(name)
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


def audit_model(
    model: torch.nn.Module,
    full_loader: Callable[[torch.nn.Module], None],
    *,
    max_snapshot_bytes: Optional[int] = None,
) -> AuditResult:
    """Snapshot parameters+buffers to host, replay full load, compare bytes.

    The snapshot holds one host copy of every parameter and buffer (for
    DSV4.1 ~66 GiB per inference rank); callers should set
    ``max_snapshot_bytes`` (or enforce an equivalent host-memory config check)
    before enabling audit on large models.
    """
    required = model_state_bytes(model)
    if max_snapshot_bytes is not None and required > max_snapshot_bytes:
        raise DirectWriteError(
            f"audit host snapshot needs {required} bytes but limit is "
            f"{max_snapshot_bytes}"
        )
    snapshot = snapshot_model_state(model)
    full_loader(model)
    return compare_model_state_bytes(snapshot, model)
