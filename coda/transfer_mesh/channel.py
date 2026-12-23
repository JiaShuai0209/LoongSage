"""TransferMesh Channel implementation.

Topology-Aware Transfer
- Same-card transfers use IPC handles
- Cross-card transfers use NCCL, broadcast from the configured ``src_rank``

This module also holds the public channel API: ``ChannelMeta`` (the configuration
callers fill in) together with ``create_sender_channel`` /
``create_receiver_channel``, which manage one process-local channel instance.
"""

from __future__ import annotations

import datetime
import logging
import math
import os
import pickle
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional, cast

import torch
import torch.distributed as dist

from ._c10d_compat import (
    _get_distributed_c10d_symbols,
    _register_process_group_ranks,
)
from coda.delta_sync import kernels
from coda.delta_sync.types import TensorEncoding

from .protocol import (
    CONTROL_IDENTITY_ORDER,
    LEGACY_PROTOCOL_VERSION,
    ManifestEntry,
    PROTOCOL_VERSION,
    MetaFrame,
    ProtocolError,
    ProtocolVersionError,
    RoundControl,
    RoundIdentity,
    StaleAttemptError,
    SyncMode,
    TensorSpec,
    TransferMode,
    index_width,
    manifest_digest,
    str_to_dtype,
    supports_delta,
    validate_frame_meta,
    validate_frame_tensor_specs,
    validate_manifest_entries,
    validate_round_identity,
)
from .topology import RankInfo, Role, partition_receivers, validate_mode_topology

logger = logging.getLogger(__name__)

# Default bucket size.  Mode A keeps one 1 GiB bucket; mode C on CUDA/NCCL
# splits the same total memory into two half-sized buffers so the compute
# stream can fill one while the communication stream sends the other.
DEFAULT_BUCKET_BYTES = 1024 * 1024 * 1024


@dataclass
class ByteStats:
    """Cumulative logical payload / metadata byte counters for a channel."""

    logical_payload_bytes: dict = field(
        default_factory=lambda: {encoding: 0 for encoding in TensorEncoding}
    )
    metadata_bytes: int = 0
    control_bytes: int = 0
    frames: int = 0
    delta_pos_bytes: int = 0
    delta_val_bytes: int = 0

    def payload_for(self, encoding) -> int:
        return int(self.logical_payload_bytes.get(TensorEncoding(encoding), 0))

    @property
    def skip_bytes(self) -> int:
        return self.payload_for(TensorEncoding.SKIP)

    @property
    def delta_bytes(self) -> int:
        return self.payload_for(TensorEncoding.DELTA) + self.payload_for(
            TensorEncoding.DELTA_INDEX
        )

    @property
    def delta_index_bytes(self) -> int:
        return self.payload_for(TensorEncoding.DELTA_INDEX)

    @property
    def full_bytes(self) -> int:
        return self.payload_for(TensorEncoding.FULL)

    @property
    def total_payload_bytes(self) -> int:
        return sum(self.logical_payload_bytes.values())

    def copy(self) -> "ByteStats":
        return ByteStats(
            logical_payload_bytes=dict(self.logical_payload_bytes),
            metadata_bytes=self.metadata_bytes,
            control_bytes=self.control_bytes,
            frames=self.frames,
            delta_pos_bytes=self.delta_pos_bytes,
            delta_val_bytes=self.delta_val_bytes,
        )


def _expandable_segments_enabled() -> bool:
    """Whether this process started with expandable CUDA segments enabled.

    There is no torch API to read the current allocator settings back, so the
    launch environment is the only source of truth.  Parsed once at import.
    """
    conf = os.environ.get("PYTORCH_ALLOC_CONF", "")
    for entry in conf.split(","):
        key, _, value = entry.partition(":")
        if key.strip() == "expandable_segments":
            return value.strip().lower() == "true"
    return False


_EXPANDABLE_SEGMENTS = _expandable_segments_enabled()


def _set_expandable_segments(enabled: bool) -> None:
    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    if setter is None:  # torch < 2.9 keeps it under torch.cuda.memory
        setter = torch.cuda.memory._set_allocator_settings
    setter(f"expandable_segments:{enabled}")


@contextmanager
def _classic_ipc_segments():
    """Allocate inside this block from a non-expandable CUDA segment.

    When ``PYTORCH_ALLOC_CONF=expandable_segments:True`` is in effect,
    ``_share_cuda_()`` stops returning a plain ``cudaIpcMemHandle`` and instead
    hands back a descriptor the receiver must import via ``pidfd_open`` +
    ``pidfd_getfd`` on the sender's process.  That import fails with ``EBADF`` on
    some kernel/container configurations, so every IPC weight transfer breaks —
    while the training process genuinely wants expandable segments to keep the
    repeatedly resized param/grad buffers from fragmenting the heap.

    A segment records the mode it was created under, so allocating just the
    shared bucket buffer with the flag off yields a classic ``cudaIpcMemHandle``
    and leaves the rest of the process expandable.  The buffer is discarded and
    reallocated on every flush, so it gains nothing from expandable segments
    anyway.

    No-op when the process never enabled expandable segments.  The switch is
    process-global, so do not allocate from other threads inside this block or
    they will get classic segments too.
    """
    if not _EXPANDABLE_SEGMENTS:
        yield
        return
    _set_expandable_segments(False)
    try:
        yield
    finally:
        _set_expandable_segments(True)


class TransferMeshChannel:
    """TransferMesh channel for weight synchronization.

    Key features:
    - Gloo for metadata and IPC handle transmission (point-to-point)
    - NCCL for bulk tensor data (cross-card broadcast)
    - IPC handles for same-card zero-copy
    - Bucket-based aggregation for reduced communication rounds
    """

    def __init__(
        self,
        master_addr: str,
        addr: str,
        gpu_id: int,
        world_size: int,
        rank: int,
        role: Role,
        src_rank: int,
        buffer_size_bytes: int = DEFAULT_BUCKET_BYTES,
        timeout: float = 300.0,
        gloo_port: int = 29500,
        device: str | torch.device | None = None,
        reuse_buffer: bool | None = None,
        mode: TransferMode | str | None = None,
    ):
        """Initialize TransferMesh channel.

        Args:
            master_addr: Rank 0 address for coordination
            addr: Local IP address
            gpu_id: Physical GPU index, used for topology/IPC routing
            world_size: Total participant count (senders + receivers)
            rank: This node's rank in the global group
            role: Whether this rank is a sender or receiver
            src_rank: The primary sender rank
            buffer_size_bytes: Bucket size threshold
            timeout: Operation timeout in seconds
            gloo_port: TCP port for the Gloo TCPStore rendezvous.
            device: Optional torch device (CPU is supported for local tests).
            reuse_buffer: Optional explicit bucket reuse override; defaults to
                True for mode C and False for mode A.
            mode: Explicit transfer mode: ``A`` legacy baseline (discard and
                unconditional ipc_collect), ``C`` delta path with source-side
                bucket reuse.  Independent from ``ChannelMeta.delta_enabled``.
        """
        self.master_addr: str = master_addr
        self.addr: str = addr
        self.gpu_id: int = gpu_id
        self.world_size: int = world_size
        self.rank: int = rank
        self.role: Role = role
        self.src_rank: int = src_rank
        self.buffer_size_bytes: int = buffer_size_bytes
        self.timeout: float = timeout
        self.gloo_port: int = gloo_port
        if device is None:
            if torch.cuda.is_available():
                self._torch_device = torch.device(
                    "cuda", torch.cuda.current_device()
                )
            else:
                self._torch_device = torch.device("cpu")
        else:
            self._torch_device = torch.device(device)
        # Local CUDA device index (always 0 in Ray actors with CUDA_VISIBLE_DEVICES
        # restricted to a single device; gpu_id may be the physical index used for
        # topology/IPC routing which can differ from the local index).
        if self._torch_device.type == "cuda":
            self._local_device = int(
                self._torch_device.index
                if self._torch_device.index is not None
                else torch.cuda.current_device()
            )
        else:
            self._local_device = 0

        # Communication groups (initialized in init_groups)
        self._gloo_group: dist.ProcessGroup | None = None  # main coordination group
        self._nccl_data_group: dist.ProcessGroup | None = None
        self._nccl_meta_group: dist.ProcessGroup | None = None

        # Topology info
        self._ipc_assignments: dict[int, list[int]] = {}
        self._nccl_receivers: list[int] = []

        # Buffer for bucket accumulation
        self._buffer: torch.Tensor | None = None
        self._buffer_offset: int = 0
        self._pending_specs: list[TensorSpec] = []
        # Two-buffer sender pipeline (CUDA + NCCL receivers only).
        self._pipeline_buffers: list[torch.Tensor | None] = [None, None]
        self._pipeline_active: int = 0
        self._pipeline_pending: dict[int, tuple[object, torch.cuda.Event]] = {}
        self._comm_stream: torch.cuda.Stream | None = None
        self._wait_seconds: float = 0.0

        if mode is None:
            self.mode = TransferMode.C if reuse_buffer else TransferMode.A
        else:
            self.mode = (
                mode if isinstance(mode, TransferMode)
                else TransferMode(str(mode).upper())
            )
        self.reuse_buffer: bool = (
            bool(reuse_buffer)
            if reuse_buffer is not None
            else self.mode is TransferMode.C
        )
        self._buffer_is_temporary: bool = False
        # Delta-sync protocol state and byte counters
        self._byte_stats = ByteStats()
        self._round_control: RoundControl | None = None
        self._received_control: RoundControl | None = None
        self._bucket_seq = 0
        self._round_active: bool = False
        self._receive_active: bool = False
        self._dirty: bool = False
        self._abort_reason: str = ""

    def init_groups(self) -> None:
        """Initialize communication groups and auto-discover topology.

        Steps:
        1. Create an independent Gloo process group via _new_process_group_helper.
           This works even when torch.distributed is already initialized with another
           backend (e.g. NCCL for TP workers) because it bypasses init_process_group
           and directly creates a new group object.
        2. Single all_gather to collect role + RankInfo from all ranks
        3. Compute IPC/NCCL topology partition
        4. Create NCCL data group and NCCL metadata group
        """
        if self._gloo_group is not None:
            logger.warning("rank %d init_groups() called but groups already initialized, skipping", self.rank)
            return
        timeout_td = datetime.timedelta(seconds=self.timeout)

        all_ranks = list(range(self.world_size))
        self._gloo_group = self._create_pg(
            all_ranks, self.rank, dist.Backend("gloo"),
            port_offset=0, group_name="transfer_mesh_gloo", timeout=timeout_td,
        )

        # Single gather: collect RankInfo from all ranks at once.
        my_info = RankInfo(
            rank=self.rank,
            gpu_id=self.gpu_id,
            ip=self.addr,
            role=self.role,
        )
        gathered: list[RankInfo] = cast(
            list[RankInfo],
            [None] * self.world_size,
        )
        dist.all_gather_object(gathered, my_info, group=self._gloo_group)

        versions = {
            int(getattr(info, "protocol_version", LEGACY_PROTOCOL_VERSION))
            for info in gathered
        }
        if versions != {PROTOCOL_VERSION}:
            raise ProtocolVersionError(
                f"unsupported/mixed TransferMesh protocol versions {sorted(versions)}; "
                f"all peers must use protocol_version {PROTOCOL_VERSION}"
            )

        # Partition receivers into IPC (same-GPU) and NCCL (cross-GPU) groups
        self._ipc_assignments, self._nccl_receivers = partition_receivers(gathered)
        validate_mode_topology(self.mode, self._ipc_assignments)

        # Create NCCL groups for cross-GPU receivers (data + metadata)
        if self._nccl_receivers:
            participants = [self.src_rank] + self._nccl_receivers
            if self.rank in participants:
                local_rank = participants.index(self.rank)

                data_backend = (
                    dist.Backend("gloo")
                    if self._torch_device.type == "cpu"
                    else dist.Backend("nccl")
                )
                self._nccl_data_group = self._create_pg(
                    participants, local_rank, data_backend,
                    port_offset=1, group_name="transfer_mesh_nccl_data", timeout=timeout_td,
                )
                self._nccl_meta_group = self._create_pg(
                    participants, local_rank, dist.Backend("gloo"),
                    port_offset=2, group_name="transfer_mesh_nccl_meta", timeout=timeout_td,
                )

        logger.info(
            "rank %d init_groups done: role=%s, ipc_assignments=%s, nccl_receivers=%s",
            self.rank, self.role, self._ipc_assignments, self._nccl_receivers,
        )

    def _create_pg(
        self,
        participants: list[int],
        local_rank: int,
        backend: object,
        *,
        port_offset: int,
        group_name: str,
        timeout: datetime.timedelta,
    ) -> dist.ProcessGroup:
        """Create a standalone process group with its own TCPStore.

        All groups created here are independent (not derived from a default
        process group), so [] is passed as ranks to _new_process_group_helper
        to avoid an internal _get_default_group() call.
        """
        PrefixStore, _new_pg_helper, _world = _get_distributed_c10d_symbols()

        store = dist.TCPStore(
            self.master_addr,
            port=self.gloo_port + port_offset,
            world_size=len(participants),
            is_master=(local_rank == 0),
            timeout=timeout,
        )
        pg = cast(
            dist.ProcessGroup,
            _new_pg_helper(
                len(participants),
                local_rank,
                [],
                backend,
                PrefixStore(group_name, store),
                group_name=group_name,
                timeout=timeout,
            )[0],
        )
        _register_process_group_ranks(
            _world, pg, {i: participants[i] for i in range(len(participants))}
        )
        return pg

    def _validate_round_control(self, control: RoundControl) -> None:
        if not isinstance(control, RoundControl):
            raise TypeError(f"expected RoundControl, got {type(control)!r}")
        if control.protocol_version < PROTOCOL_VERSION:
            raise ProtocolVersionError(
                f"control protocol_version {control.protocol_version} is below "
                f"{PROTOCOL_VERSION}"
            )
        if control.sync_mode is SyncMode.DELTA and not supports_delta(control.protocol_version):
            raise ProtocolVersionError(
                f"protocol_version {control.protocol_version} cannot carry DELTA"
            )
        if control.sync_mode is SyncMode.FULL:
            count = validate_manifest_entries(control.manifest)
            if control.tensor_count and control.tensor_count != count:
                raise ProtocolError(
                    f"manifest count {count} != tensor_count {control.tensor_count}"
                )
            if not control.manifest_digest:
                raise ProtocolError("FULL control frame requires manifest_digest")
            actual = manifest_digest(control.manifest)
            if control.manifest_digest != actual:
                raise ProtocolError(
                    f"manifest digest mismatch: {control.manifest_digest} != {actual}"
                )
        else:
            if not control.manifest_digest:
                raise ProtocolError(
                    "DELTA control frame requires manifest_digest"
                )
            if not control.plan:
                raise ProtocolError("DELTA control frame requires plan bytes")
            if control.tensor_count != len(control.plan):
                raise ProtocolError(
                    f"plan length {len(control.plan)} != tensor_count "
                    f"{control.tensor_count}"
                )
            for value in control.plan:
                if int(value) > int(TensorEncoding.DELTA_INDEX.value):
                    raise ProtocolError(f"invalid plan encoding value {value}")

    def _flush_bucket(self, is_end: bool = False, aborted: bool = False) -> None:
        """Send accumulated bucket to receivers. Sender only."""
        if self.role != Role.SENDER:
            raise RuntimeError("_flush_bucket must only be called by sender")
        if not self._pending_specs and not is_end and not aborted:
            return

        control = self._round_control
        if control is not None:
            frame_protocol_version = control.protocol_version
            frame_sync_mode = control.sync_mode
            frame_table_epoch = control.table_epoch
            frame_attempt_id = control.attempt_id
            frame_base_version = control.base_version
            frame_target_version = control.target_version
            frame_group_epoch = control.group_epoch
        else:
            frame_protocol_version = LEGACY_PROTOCOL_VERSION
            frame_sync_mode = SyncMode.FULL
            frame_table_epoch = 0
            frame_attempt_id = 0
            frame_base_version = 0
            frame_target_version = 0
            frame_group_epoch = 0
        abort_reason = self._abort_reason if aborted else ""
        meta = MetaFrame(
            is_end=is_end,
            tensor_specs=[] if aborted else self._pending_specs.copy(),
            payload_numel=0 if aborted else self._buffer_offset,
            protocol_version=frame_protocol_version,
            sync_mode=frame_sync_mode,
            table_epoch=frame_table_epoch,
            attempt_id=frame_attempt_id,
            base_version=frame_base_version,
            target_version=frame_target_version,
            group_epoch=frame_group_epoch,
            bucket_seq=self._bucket_seq,
            aborted=aborted,
            abort_reason=abort_reason,
        )
        serialized_meta = meta.serialize()

        # Broadcast metadata to NCCL receivers (only src_rank sends)
        if self._nccl_receivers and self.rank == self.src_rank:
            self._broadcast_nccl_metadata(meta, serialized_meta)

        payload = (
            self._buffer[: self._buffer_offset]
            if self._pending_specs and self._buffer is not None and not aborted
            else None
        )

        my_ipc_receivers = self._ipc_assignments.get(self.rank, [])
        if my_ipc_receivers:
            self._send_ipc(payload, my_ipc_receivers, meta)

        was_temporary = self._buffer_is_temporary
        use_pipeline = (
            payload is not None
            and not aborted
            and not was_temporary
            and self._pipeline_capable()
        )
        if use_pipeline:
            self._launch_pipeline_send(payload, self._pipeline_active)
        elif payload is not None and self._nccl_receivers and self.rank == self.src_rank:
            self._send_nccl(payload)

        self._byte_stats.metadata_bytes += len(serialized_meta)
        self._byte_stats.frames += 1
        self._bucket_seq += 1
        self._pending_specs.clear()
        self._buffer_offset = 0
        self._buffer_is_temporary = False
        if use_pipeline:
            # Keep the just-sent buffer alive until its async broadcast finishes
            # and switch the compute stream to the other slot.
            self._pipeline_active = 1 - self._pipeline_active
            self._buffer = self._pipeline_buffers[self._pipeline_active]
            if self._buffer is not None:
                self._buffer_offset = 0
        else:
            keep_buffer = (
                self.reuse_buffer
                and not my_ipc_receivers
                and not was_temporary
                and not aborted
                and not self._pipeline_capable()
            )
            if not keep_buffer:
                self._buffer = None
            if self._pipeline_capable() and (was_temporary or aborted):
                # Oversized temporary/aborted path in pipeline mode: leave the
                # pipeline slots ready for reuse.
                self._pipeline_buffers = [None, None]
                self._pipeline_active = 0
        if is_end and not aborted:
            self._round_control = None
            self._bucket_seq = 0
            self._round_active = False
        if aborted:
            self._round_control = None
            self._bucket_seq = 0
            self._round_active = False
            self._dirty = True
            if self._pipeline_pending:
                self._wait_all_pipeline()

        if self.reuse_buffer:
            if any(self._ipc_assignments.values()) and torch.cuda.is_available():
                torch.cuda.ipc_collect()
        else:
            # A path: exactly the legacy fe0aee7 behavior.
            torch.cuda.ipc_collect()

    def _broadcast_nccl_metadata(
        self, meta: MetaFrame, serialized: bytes | None = None
    ) -> None:
        """Broadcast metadata to NCCL receivers via _nccl_meta_group."""
        if self._nccl_meta_group is None:
            return

        meta_bytes = serialized if serialized is not None else meta.serialize()
        meta_list: list[bytes | None] = (
            [meta_bytes] if self.rank == self.src_rank else [None]
        )
        with self._wait_timer():
            dist.broadcast_object_list(
                meta_list, src=self.src_rank, group=self._nccl_meta_group
            )

    def _send_ipc(self, tensor: torch.Tensor | None, receiver_ranks: list[int], meta: MetaFrame) -> None:
        """Send tensor (or end marker) to same-card receivers via IPC handle.

        Args:
            tensor: Payload tensor, or None for end marker.
            receiver_ranks: List of receiver ranks on the same card.
            meta: MetaFrame describing the bucket.
        """
        if tensor is not None:
            ipc_handle: object = tensor.untyped_storage()._share_cuda_()
            handle_data: dict[str, object] = {
                "ipc_handle": ipc_handle,
                "size": tensor.numel(),
                "dtype": str(tensor.dtype),
                "shape": tuple(tensor.shape),
                "meta": meta,
            }
        else:
            handle_data = {"meta": meta}

        handle_bytes = pickle.dumps(handle_data)
        payload = torch.tensor(list(handle_bytes), dtype=torch.uint8)
        header = torch.tensor([len(handle_bytes)], dtype=torch.int64)

        for recv_rank in receiver_ranks:
            with self._wait_timer():
                _ = dist.send(header, dst=recv_rank, group=self._gloo_group)
                _ = dist.send(payload, dst=recv_rank, group=self._gloo_group)

    def _send_nccl(self, tensor: torch.Tensor) -> None:
        """Broadcast tensor to cross-card receivers via NCCL data group."""
        if self._nccl_data_group is not None:
            _ = dist.broadcast(tensor, src=self.src_rank, group=self._nccl_data_group)

    def _recv_ipc(self, sender_rank: int) -> tuple[torch.Tensor, MetaFrame]:
        """Receive tensor and metadata from same-card sender via IPC handle."""
        # Phase 1: receive 8-byte header containing payload size
        header = torch.empty(1, dtype=torch.int64)
        _ = dist.recv(header, src=sender_rank, group=self._gloo_group)
        size = int(header.item())
        if size <= 0:
            raise RuntimeError(
                f"_recv_ipc: received non-positive payload size {size} from "
                f"rank {sender_rank}, likely data corruption or protocol mismatch"
            )

        # Phase 2: receive payload of exact size
        payload = torch.empty(size, dtype=torch.uint8)
        _ = dist.recv(payload, src=sender_rank, group=self._gloo_group)

        handle_bytes = payload.numpy().tobytes()
        handle_data: dict[str, object] = cast(dict[str, object], pickle.loads(handle_bytes))
        meta = cast(MetaFrame, handle_data["meta"])

        if meta.is_end and not meta.tensor_specs:
            return torch.empty(0, device=self._local_device), meta

        # The IPC handle tuple from _share_cuda_() has the sender's local device
        # ordinal (always 0 for Ray actors with CUDA_VISIBLE_DEVICES=N) as the first
        # element.  Replace it with self._local_device so _new_shared_cuda opens
        # the shared memory directly on the receiver's target device — no copy needed.
        from torch.storage import UntypedStorage
        ipc_handle = cast(tuple, handle_data["ipc_handle"])
        if ipc_handle[0] != self._local_device:
            ipc_handle = (self._local_device,) + ipc_handle[1:]
        storage = UntypedStorage._new_shared_cuda(*ipc_handle)
        dtype = str_to_dtype(cast(str, handle_data["dtype"]))
        size = cast(int, handle_data["size"])
        tensor = torch.empty(size, dtype=dtype, device=self._local_device)
        tensor.set_(storage)

        return tensor, meta

    def _recv_nccl(self, numel: int, dtype: torch.dtype) -> torch.Tensor:
        """Receive tensor via broadcast from the data group."""
        tensor = torch.empty(numel, dtype=dtype, device=self._torch_device)
        if self._nccl_data_group is not None:
            with self._wait_timer():
                _ = dist.broadcast(
                    tensor, src=self.src_rank, group=self._nccl_data_group
                )
        return tensor

    def _synchronize_device(self) -> None:
        if self._torch_device.type == "cuda":
            torch.cuda.synchronize(self._local_device)

    @contextmanager
    def _wait_timer(self):
        """Account host time blocked waiting on a transfer operation."""
        from coda.delta_sync.timing import maybe_synchronize

        # With WEIGHT_SYNC_PRECISE_TIMING=1, drain queued GPU work before
        # starting the wait clock so encode/apply GPU time is not charged to
        # the wait segment.  Default mode has no extra synchronize.
        maybe_synchronize()
        start = time.perf_counter()
        try:
            yield
        finally:
            self._wait_seconds += time.perf_counter() - start

    def get_wait_seconds(self) -> float:
        """Cumulative host seconds blocked in transfer waits on this channel."""
        return float(self._wait_seconds)

    def _pipeline_capable(self) -> bool:
        return (
            self._torch_device.type == "cuda"
            and self.role is Role.SENDER
            and self.reuse_buffer
            and self.rank == self.src_rank
            and bool(self._nccl_receivers)
            and not any(self._ipc_assignments.values())
        )

    def _bucket_limit(self) -> int:
        """Per-buffer capacity: C pipeline splits the configured total in two."""
        if self._pipeline_capable():
            return max(1, self.buffer_size_bytes // 2)
        return self.buffer_size_bytes

    def _wait_slot(self, slot: int) -> None:
        pending = self._pipeline_pending.pop(slot, None)
        if pending is None:
            return
        work, event = pending
        with self._wait_timer():
            if work is not None:
                try:
                    work.wait()
                except Exception:
                    pass
            event.synchronize()

    def _wait_all_pipeline(self) -> None:
        for slot in list(self._pipeline_pending):
            self._wait_slot(slot)

    def _launch_pipeline_send(self, payload: torch.Tensor, slot: int) -> None:
        if self._comm_stream is None:
            self._comm_stream = torch.cuda.Stream(device=self._torch_device)
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self._torch_device))
        self._comm_stream.wait_event(ready)
        with torch.cuda.stream(self._comm_stream):
            work = dist.broadcast(
                payload,
                src=self.src_rank,
                group=self._nccl_data_group,
                async_op=True,
            )
            done = torch.cuda.Event()
            done.record(self._comm_stream)
        self._pipeline_pending[slot] = (work, done)

    def _ensure_pipeline_buffer_space(self, nbytes: int) -> None:
        limit = self._bucket_limit()
        if nbytes > limit:
            if self._pending_specs:
                self._flush_bucket()
            self._wait_all_pipeline()
            self._buffer = torch.empty(
                nbytes, dtype=torch.uint8, device=self._torch_device
            )
            self._buffer_offset = 0
            self._buffer_is_temporary = True
            return
        slot = self._pipeline_active
        if slot in self._pipeline_pending:
            self._wait_slot(slot)
        if (
            self._buffer is not None
            and not self._buffer_is_temporary
            and self._buffer_offset + nbytes <= limit
        ):
            return
        if self._pending_specs:
            self._flush_bucket()
            slot = self._pipeline_active
            if slot in self._pipeline_pending:
                self._wait_slot(slot)
            if (
                self._buffer is not None
                and not self._buffer_is_temporary
                and self._buffer_offset + nbytes <= limit
            ):
                return
        buf = self._pipeline_buffers[slot]
        if buf is None or buf.numel() != limit:
            buf = torch.empty(
                limit, dtype=torch.uint8, device=self._torch_device
            )
            self._pipeline_buffers[slot] = buf
        self._buffer = buf
        self._buffer_offset = 0
        self._buffer_is_temporary = False

    def _ensure_buffer_space(self, nbytes: int) -> None:
        if self._pipeline_capable():
            self._ensure_pipeline_buffer_space(nbytes)
            return
        if nbytes > self.buffer_size_bytes:
            # Oversized tensor uses a one-off temporary bucket and does not
            # change the normal bucket budget or linger afterward.
            if self._pending_specs:
                self._flush_bucket()
            if self._buffer is None or self._buffer.numel() < nbytes:
                with _classic_ipc_segments():
                    self._buffer = torch.empty(
                        nbytes,
                        dtype=torch.uint8,
                        device=self._torch_device,
                    )
            self._buffer_offset = 0
            self._buffer_is_temporary = True
            return
        if (
            self._buffer is not None
            and not self._buffer_is_temporary
            and self._buffer_offset + nbytes <= self.buffer_size_bytes
        ):
            return
        if self._pending_specs:
            self._flush_bucket()
            if (
                self._buffer is not None
                and not self._buffer_is_temporary
                and self._buffer_offset + nbytes <= self.buffer_size_bytes
            ):
                return
        if (
            self._buffer is None
            or self._buffer_is_temporary
            or self._buffer.numel() != self.buffer_size_bytes
        ):
            with _classic_ipc_segments():
                self._buffer = torch.empty(
                    self.buffer_size_bytes,
                    dtype=torch.uint8,
                    device=self._torch_device,
                )
            self._buffer_is_temporary = False
        self._buffer_offset = 0

    def _append_full(self, name: str, tensor: torch.Tensor, tensor_id: int | None) -> None:
        raw = tensor.detach().flatten().contiguous().view(torch.uint8)
        tensor_bytes = raw.numel()
        self._ensure_buffer_space(tensor_bytes)
        assert self._buffer is not None
        start = self._buffer_offset
        self._buffer[start : start + tensor_bytes] = raw
        self._buffer_offset += tensor_bytes
        numel = tensor.numel()
        self._pending_specs.append(
            TensorSpec(
                name=name,
                shape=tuple(tensor.shape),
                offset=start,
                dtype=str(tensor.dtype),
                tensor_id=tensor_id,
                encoding=TensorEncoding.FULL,
                bit_length=numel,
                value_count=numel,
                bitmap_offset=start,
                value_offset=start,
            )
        )
        self._byte_stats.logical_payload_bytes[TensorEncoding.FULL] += tensor_bytes
        if self._buffer_offset >= self._bucket_limit():
            self._flush_bucket()

    def send(self, named_tensor: tuple[str, torch.Tensor] | None, flush: bool = False) -> None:
        """Send tensor through channel.

        Args:
            named_tensor: (name, tensor) tuple, or None for end marker
            flush: Force flush even if under buffer threshold; sets is_end=True
        """
        if self.role != Role.SENDER:
            raise RuntimeError("Only senders can call send()")
        if self._dirty:
            raise ProtocolError("channel is dirty after an aborted/failed round")

        if named_tensor is None or flush:
            self._flush_bucket(is_end=True)
            return

        name, tensor = named_tensor
        self._append_full(name, tensor, tensor_id=None)

    def send_full(self, *, tensor_id: int, name: str, tensor: torch.Tensor) -> None:
        """Append one full HF output tensor to the channel bucket."""
        if self.role != Role.SENDER:
            raise RuntimeError("Only senders can call send_full()")
        if self._dirty:
            raise ProtocolError("channel is dirty after an aborted/failed round")
        if self._round_control is None:
            raise ProtocolError(
                "round control must be broadcast before sending v2 tensors"
            )
        if self.rank != self.src_rank:
            raise ProtocolError(
                "only broadcast source may pack v2 tensors"
            )
        self._append_full(name, tensor, tensor_id=tensor_id)

    def reserve_bytes(self, nbytes: int) -> tuple[torch.Tensor, int]:
        """Reserve ``nbytes`` in the current sender bucket and return its view/offset."""
        if self.role is not Role.SENDER:
            raise RuntimeError("Only senders can reserve bucket bytes")
        if self._dirty:
            raise ProtocolError("channel is dirty after an aborted/failed round")
        if self._round_control is None:
            raise ProtocolError(
                "round control must be broadcast before sending v2 tensors"
            )
        if self.rank != self.src_rank:
            raise ProtocolError("only broadcast source may pack v2 tensors")
        if nbytes < 0:
            raise ValueError("nbytes must be non-negative")
        self._ensure_buffer_space(nbytes)
        assert self._buffer is not None
        start = self._buffer_offset
        return self._buffer[start : start + nbytes], start

    def _commit_reserved(
        self,
        start: int,
        nbytes: int,
        *,
        tensor_id: int,
        name: str,
        tensor: torch.Tensor,
        packed_bitmap: Optional[torch.Tensor],
        value_count: int,
        encoding: TensorEncoding = TensorEncoding.DELTA,
        mask_bytes: int = 0,
    ) -> None:
        mask_len = mask_bytes if packed_bitmap is None else packed_bitmap.numel()
        self._buffer_offset = start + nbytes
        bit_length = tensor.numel()
        self._pending_specs.append(
            TensorSpec(
                name=name,
                shape=tuple(tensor.shape),
                offset=start,
                dtype=str(tensor.dtype),
                tensor_id=tensor_id,
                encoding=encoding,
                bit_length=bit_length,
                value_count=value_count,
                bitmap_offset=start,
                value_offset=start + mask_len,
            )
        )
        self._byte_stats.logical_payload_bytes[encoding] += nbytes
        self._byte_stats.delta_pos_bytes += mask_len
        self._byte_stats.delta_val_bytes += int(value_count) * tensor.element_size()
        if self._buffer_offset >= self._bucket_limit():
            self._flush_bucket()

    def send_delta_inplace(
        self,
        *,
        tensor_id: int,
        name: str,
        tensor: torch.Tensor,
        packed_bitmap: torch.Tensor,
        value_count: int,
        encoding: TensorEncoding = TensorEncoding.DELTA,
    ) -> None:
        """Write bitmap (or index list) + selected changed values directly into the bucket."""
        if self.role is not Role.SENDER:
            raise RuntimeError("Only senders can call send_delta()")
        if self._dirty:
            raise ProtocolError("channel is dirty after an aborted/failed round")
        if self._round_control is None:
            raise ProtocolError(
                "round control must be broadcast before sending v2 tensors"
            )
        if self.rank != self.src_rank:
            raise ProtocolError("only broadcast source may pack v2 tensors")
        if packed_bitmap.dtype != torch.uint8:
            raise ValueError("packed_bitmap must be uint8")
        bit_length = tensor.numel()
        expected_bitmap_bytes = (bit_length + 7) // 8
        if packed_bitmap.numel() != expected_bitmap_bytes:
            raise ValueError(
                f"packed_bitmap has {packed_bitmap.numel()} bytes, expected "
                f"{expected_bitmap_bytes} for {bit_length} bits"
            )
        if value_count < 0 or value_count > bit_length:
            raise ValueError(
                f"value_count {value_count} outside [0, {bit_length}]"
            )
        if encoding not in (TensorEncoding.DELTA, TensorEncoding.DELTA_INDEX):
            raise ValueError(f"unsupported delta encoding {encoding!r}")
        elem_size = tensor.element_size()
        if encoding is TensorEncoding.DELTA_INDEX:
            width = index_width(bit_length)
            mask_bytes = int(value_count) * width
        else:
            width = 0
            mask_bytes = packed_bitmap.numel()
        values_bytes = int(value_count) * elem_size
        total_bytes = mask_bytes + values_bytes
        view, start = self.reserve_bytes(total_bytes)
        if encoding is TensorEncoding.DELTA_INDEX:
            if mask_bytes:
                kernels.bitmap_to_indices_into(
                    packed_bitmap,
                    bit_length,
                    int(value_count),
                    view[:mask_bytes],
                    width,
                )
        elif mask_bytes:
            view[:mask_bytes].copy_(
                packed_bitmap.detach().flatten().contiguous().view(torch.uint8)
            )
        if values_bytes:
            kernels.select_changed_into(
                tensor,
                packed_bitmap,
                bit_length,
                int(value_count),
                view[mask_bytes:total_bytes],
            )
        self._commit_reserved(
            start,
            total_bytes,
            tensor_id=tensor_id,
            name=name,
            tensor=tensor,
            packed_bitmap=None if encoding is TensorEncoding.DELTA_INDEX else packed_bitmap,
            value_count=int(value_count),
            encoding=encoding,
            mask_bytes=mask_bytes,
        )

    def send_delta(
        self,
        *,
        tensor_id: int,
        name: str,
        tensor: torch.Tensor,
        packed_bitmap: torch.Tensor,
        values: torch.Tensor | None = None,
        value_count: int | None = None,
    ) -> None:
        """Append one DELTA tensor: packed HF bitmap bytes then changed values."""
        if values is None:
            if value_count is None:
                raise ValueError("send_delta requires values or value_count")
            self.send_delta_inplace(
                tensor_id=tensor_id,
                name=name,
                tensor=tensor,
                packed_bitmap=packed_bitmap,
                value_count=int(value_count),
            )
            return
        if self.role != Role.SENDER:
            raise RuntimeError("Only senders can call send_delta()")
        if self._dirty:
            raise ProtocolError("channel is dirty after an aborted/failed round")
        if self._round_control is None:
            raise ProtocolError(
                "round control must be broadcast before sending v2 tensors"
            )
        if self.rank != self.src_rank:
            raise ProtocolError(
                "only broadcast source may pack v2 tensors"
            )
        if packed_bitmap.dtype != torch.uint8:
            raise ValueError("packed_bitmap must be uint8")
        if values.dtype != tensor.dtype:
            raise ValueError(
                f"values dtype {values.dtype} != tensor dtype {tensor.dtype}"
            )
        bit_length = tensor.numel()
        expected_bitmap_bytes = (bit_length + 7) // 8
        if packed_bitmap.numel() != expected_bitmap_bytes:
            raise ValueError(
                f"packed_bitmap has {packed_bitmap.numel()} bytes, expected "
                f"{expected_bitmap_bytes} for {bit_length} bits"
            )
        if values.numel() == 0 and tensor.numel() != 0:
            value_count = 0
        else:
            value_count = values.numel()
        bitmap_raw = packed_bitmap.detach().flatten().contiguous().view(torch.uint8)
        values_raw = values.detach().flatten().contiguous().view(torch.uint8)
        total_bytes = bitmap_raw.numel() + values_raw.numel()
        self._ensure_buffer_space(total_bytes)
        assert self._buffer is not None
        start = self._buffer_offset
        bitmap_end = start + bitmap_raw.numel()
        self._buffer[start:bitmap_end] = bitmap_raw
        self._buffer[bitmap_end : start + total_bytes] = values_raw
        self._buffer_offset += total_bytes
        self._pending_specs.append(
            TensorSpec(
                name=name,
                shape=tuple(tensor.shape),
                offset=start,
                dtype=str(tensor.dtype),
                tensor_id=tensor_id,
                encoding=TensorEncoding.DELTA,
                bit_length=bit_length,
                value_count=value_count,
                bitmap_offset=start,
                value_offset=bitmap_end,
            )
        )
        self._byte_stats.logical_payload_bytes[TensorEncoding.DELTA] += total_bytes
        self._byte_stats.delta_pos_bytes += bitmap_raw.numel()
        self._byte_stats.delta_val_bytes += values_raw.numel()
        if self._buffer_offset >= self._bucket_limit():
            self._flush_bucket()

    def send_end(self) -> None:
        """End the local round on every sender rank.

        Only the broadcast source emits a wire end frame; non-source senders
        clear their local round state without creating fake frames or bytes.
        """
        if self.role != Role.SENDER:
            raise RuntimeError("Only senders can call send_end()")
        if self._dirty:
            raise ProtocolError("channel is dirty after an aborted/failed round")
        if not self._round_active or self._round_control is None:
            raise ProtocolError("no active round control to end")
        if self.rank == self.src_rank:
            self._flush_bucket(is_end=True)
            if self._pipeline_pending:
                self._wait_all_pipeline()
            if self._pipeline_capable():
                self._pipeline_active = 0
                self._buffer = self._pipeline_buffers[0]
                self._buffer_offset = 0
                self._buffer_is_temporary = False
        else:
            self._pending_specs.clear()
            self._buffer_offset = 0
            self._round_control = None
            self._bucket_seq = 0
            self._round_active = False

    def send_abort(self, reason: str = "") -> None:
        """Abort the current round locally on every sender rank.

        The broadcast source sends an aborted wire end frame; non-source
        senders only invalidate local state (no wire frame, no byte stats).
        """
        if self.role != Role.SENDER:
            raise RuntimeError("Only senders can call send_abort()")
        self._abort_reason = str(reason)
        if self.rank == self.src_rank and self._round_active:
            self._flush_bucket(is_end=True, aborted=True)
            if self._pipeline_pending:
                self._wait_all_pipeline()
        else:
            self._pending_specs.clear()
            self._buffer_offset = 0
            self._round_control = None
            self._bucket_seq = 0
            self._round_active = False
            self._dirty = True

    def mark_dirty(self, reason: str = "") -> None:
        """Mark the channel unusable after a failed cleanup/abort."""
        if reason:
            self._abort_reason = str(reason)
        self._pending_specs.clear()
        self._buffer_offset = 0
        self._round_control = None
        self._bucket_seq = 0
        self._round_active = False
        self._receive_active = False
        self._received_control = None
        self._dirty = True

    def broadcast_round_control(self, control: RoundControl) -> None:
        """Begin a v2 round and broadcast control on the all-rank Gloo group.

        All sender ranks call this together before the first bucket; only
        ``src_rank``'s object is transmitted and must match every rank's local
        control.
        """
        if self.role != Role.SENDER:
            raise RuntimeError("Only senders can broadcast round control")
        if self._dirty:
            raise ProtocolError("channel is dirty after an aborted/failed round")
        if self._round_active:
            raise ProtocolError("previous round control is still active")
        if not isinstance(control, RoundControl):
            raise TypeError(f"expected RoundControl, got {type(control)!r}")
        self._validate_round_control(control)
        payload = control.serialize() if self.rank == self.src_rank else None
        if self._gloo_group is not None:
            objects: list[bytes | None] = [payload]
            with self._wait_timer():
                dist.broadcast_object_list(
                    objects, src=self.src_rank, group=self._gloo_group
                )
            raw = objects[0]
            if raw is None:
                raise ProtocolError("round control broadcast returned None")
            received = RoundControl.deserialize(raw)
            self._validate_round_control(received)
            if received != control:
                raise ProtocolError(
                    "round control differs between sender ranks"
                )
            control = received
        if self.rank == self.src_rank:
            self._byte_stats.control_bytes += len(payload or b"")
        self._round_control = control
        self._bucket_seq = 0
        self._round_active = True
        self._dirty = False

    def receive_round_control(
        self,
        *,
        expected_table_epoch: int | None = None,
        expected_manifest_digest: str | None = None,
        expected_attempt_id: int | None = None,
        expected_sync_mode: SyncMode | str | None = None,
        expected_base_version: int | None = None,
        expected_target_version: int | None = None,
        expected_group_epoch: int | None = None,
        expected_protocol_version: int | None = None,
    ) -> RoundControl:
        """Begin a v2 receive round: receive and validate control frame."""
        if self.role != Role.RECEIVER:
            raise RuntimeError("Only receivers can receive round control")
        if self._dirty:
            raise ProtocolError("channel is dirty after an aborted/failed round")
        if self._receive_active:
            raise ProtocolError("previous receive round is still active")
        if self._gloo_group is None:
            raise RuntimeError("Gloo group is not initialized")
        objects: list[bytes | None] = [None]
        with self._wait_timer():
            dist.broadcast_object_list(
                objects, src=self.src_rank, group=self._gloo_group
            )
        raw = objects[0]
        if raw is None:
            raise ProtocolError("round control broadcast returned None")
        control = RoundControl.deserialize(raw)
        self._validate_round_control(control)
        validate_round_identity(
            RoundIdentity.from_control(control),
            RoundIdentity(
                table_epoch=expected_table_epoch,
                attempt_id=expected_attempt_id,
                base_version=expected_base_version,
                target_version=expected_target_version,
                group_epoch=expected_group_epoch,
                sync_mode=(
                    expected_sync_mode
                    if isinstance(expected_sync_mode, SyncMode)
                    else (
                        SyncMode(str(expected_sync_mode))
                        if expected_sync_mode is not None
                        else None
                    )
                ),
                manifest_digest=expected_manifest_digest,
                protocol_version=expected_protocol_version,
            ),
            context="control",
            order=CONTROL_IDENTITY_ORDER,
        )
        self._received_control = control
        self._receive_active = True
        self._byte_stats.control_bytes += len(raw)
        return control

    def exchange_rollout_reports(
        self,
        local_report: Optional[RolloutRankReport] = None,
    ) -> list[RolloutRankReport]:
        """Exchange per-rank inference reports on the existing all-rank Gloo group.

        Every rank in the channel world calls this once per v2 round: training
        ranks after ``send_end`` (with ``None``), receivers after finishing the
        round (with their :class:`RolloutRankReport`).  Only the training
        broadcast source returns the sorted receiver reports; all other ranks
        return an empty list.  The channel timeout is finite and bounds the
        collective.
        """
        from coda.delta_sync.reports import RolloutRankReport

        if self._gloo_group is None:
            raise RuntimeError("Gloo group is not initialized")
        if not math.isfinite(float(self.timeout)) or float(self.timeout) <= 0:
            raise ProtocolError(
                f"rollout report exchange requires a finite timeout, got {self.timeout}"
            )
        if self.role == Role.SENDER:
            if local_report is not None:
                raise ProtocolError("sender ranks must not send a rollout report")
        elif not isinstance(local_report, RolloutRankReport):
            raise ProtocolError(
                "receiver must send a RolloutRankReport to exchange_rollout_reports"
            )
        gathered: list[object] = [None] * self.world_size
        with self._wait_timer():
            dist.all_gather_object(gathered, local_report, group=self._gloo_group)
        reports: list[RolloutRankReport] = []
        seen: set[int] = set()
        for item in gathered:
            if item is None:
                continue
            if not isinstance(item, RolloutRankReport):
                raise ProtocolError(
                    f"unexpected rollout report type {type(item)!r}"
                )
            if item.rank in seen:
                raise ProtocolError(f"duplicate rollout report rank {item.rank}")
            seen.add(item.rank)
            reports.append(item)
        if self.role == Role.SENDER and self.rank == self.src_rank:
            return sorted(reports, key=lambda report: report.rank)
        return []

    def _iter_received_frames(self) -> Iterator[tuple[torch.Tensor, MetaFrame]]:
        if self.role != Role.RECEIVER:
            raise RuntimeError("Only receivers can receive frames")
        my_sender = None
        for sender_rank, receivers in self._ipc_assignments.items():
            if self.rank in receivers:
                my_sender = sender_rank
                break
        use_ipc = my_sender is not None
        if not use_ipc and not (
            self._nccl_receivers and self._nccl_meta_group is not None
        ):
            raise RuntimeError(
                f"Receiver rank {self.rank} has no IPC sender and no NCCL "
                f"metadata group; check topology configuration"
            )
        while True:
            if use_ipc:
                try:
                    with self._wait_timer():
                        payload, meta = self._recv_ipc(my_sender)
                except RuntimeError as e:
                    if "Closed" in str(e) or "EOF" in str(e):
                        break
                    raise
            else:
                meta_list: list[bytes | None] = [None]
                with self._wait_timer():
                    dist.broadcast_object_list(
                        meta_list, src=self.src_rank, group=self._nccl_meta_group
                    )
                raw_meta = meta_list[0]
                if raw_meta is None:
                    raise RuntimeError(
                        "broadcast_object_list returned None; expected serialised MetaFrame"
                    )
                meta = MetaFrame.deserialize(raw_meta)
                if meta.tensor_specs:
                    payload = self._recv_nccl(meta.payload_numel, torch.uint8)
                else:
                    payload = torch.empty(
                        0, dtype=torch.uint8, device=self._torch_device
                    )
            yield payload, meta
            if use_ipc:
                self._synchronize_device()
            if meta.is_end:
                break

    def iter_frames(
        self,
        *,
        expected_attempt_id: int | None = None,
        expected_table_epoch: int | None = None,
        expected_sync_mode: SyncMode | str | None = None,
        expected_protocol_version: int | None = None,
        expected_base_version: int | None = None,
        expected_target_version: int | None = None,
        expected_group_epoch: int | None = None,
        manifest=None,
    ) -> Iterator[tuple[torch.Tensor, MetaFrame]]:
        """Yield validated ``(payload, meta)`` frames including the end frame.

        When a control frame was received, every expected field defaults from
        that control.  v2 bucket_seq values must be contiguous from 0, frames
        must end with an explicit end frame, and if ``manifest`` is supplied
        every spec is bound to the manifest entry with exact payload coverage.
        """
        if self.role != Role.RECEIVER:
            raise RuntimeError("Only receivers can call iter_frames()")
        if self._dirty:
            raise ProtocolError("channel is dirty after an aborted/failed round")
        control = self._received_control
        if control is not None:
            if expected_attempt_id is None:
                expected_attempt_id = control.attempt_id
            if expected_table_epoch is None:
                expected_table_epoch = control.table_epoch
            if expected_sync_mode is None:
                expected_sync_mode = control.sync_mode
            if expected_protocol_version is None:
                expected_protocol_version = control.protocol_version
            if expected_base_version is None:
                expected_base_version = control.base_version
            if expected_target_version is None:
                expected_target_version = control.target_version
            if expected_group_epoch is None:
                expected_group_epoch = control.group_epoch
            if manifest is None and control.manifest:
                manifest = control.manifest
        manifest_by_id = None
        if manifest is not None:
            entries = list(manifest)
            count = validate_manifest_entries(entries)
            manifest_by_id = {entry.tensor_id: entry for entry in entries}
        next_bucket_seq = 0
        last_tensor_id = -1
        saw_end = False
        for payload, meta in self._iter_received_frames():
            if meta.aborted:
                self._receive_active = False
                self._received_control = None
                self._dirty = True
                raise ProtocolError(
                    f"round aborted by sender: {meta.abort_reason}"
                )
            validate_frame_meta(
                meta,
                expected_attempt_id=expected_attempt_id,
                expected_table_epoch=expected_table_epoch,
                expected_sync_mode=expected_sync_mode,
                expected_protocol_version=expected_protocol_version,
                expected_base_version=expected_base_version,
                expected_target_version=expected_target_version,
                expected_group_epoch=expected_group_epoch,
            )
            if meta.protocol_version >= PROTOCOL_VERSION:
                if meta.bucket_seq != next_bucket_seq:
                    raise ProtocolError(
                        f"bucket_seq {meta.bucket_seq} != expected "
                        f"{next_bucket_seq}"
                    )
                for spec in meta.tensor_specs:
                    if spec.tensor_id is not None:
                        if spec.tensor_id <= last_tensor_id:
                            raise ProtocolError(
                                f"frame specs not in ascending manifest order: "
                                f"{spec.tensor_id} after {last_tensor_id}"
                            )
                        last_tensor_id = spec.tensor_id
                if manifest_by_id is not None:
                    validate_frame_tensor_specs(
                        meta, manifest_by_id, payload_numel=payload.numel()
                    )
                elif meta.tensor_specs:
                    # Even without an external manifest, enforce shape/dtype/
                    # bit_length binding and exact segment coverage.
                    local_manifest = {}
                    for spec in meta.tensor_specs:
                        if spec.tensor_id is None:
                            raise ProtocolError(
                                f"spec {spec.name!r} has no tensor_id"
                            )
                        if spec.tensor_id in local_manifest:
                            raise ProtocolError(
                                f"duplicate tensor_id {spec.tensor_id} in frame"
                            )
                        local_manifest[spec.tensor_id] = ManifestEntry(
                            tensor_id=spec.tensor_id,
                            hf_name=spec.name,
                            shape=tuple(spec.shape),
                            dtype=spec.dtype,
                        )
                    validate_frame_tensor_specs(
                        meta, local_manifest, payload_numel=payload.numel()
                    )
            next_bucket_seq += 1
            if meta.is_end:
                saw_end = True
                self._receive_active = False
                self._received_control = None
            yield payload, meta
            if meta.is_end:
                break
        if not saw_end:
            self._dirty = True
            self._receive_active = False
            self._received_control = None
            raise ProtocolError("frame stream ended without an end frame")

    def get_iterator(
        self,
        yield_buckets: bool = False,
    ) -> Iterator[tuple[str, torch.Tensor] | tuple[torch.Tensor, MetaFrame]]:
        """Get iterator for receiving tensors.

        Args:
            yield_buckets: If False (default), yields (name, tensor) for each tensor
                in the bucket. If True, yields (payload, meta) for each bucket,
                where payload is the raw flat GPU tensor and meta contains tensor_specs
                describing the layout — allowing the caller to unpack tensors themselves.

        Yields:
            yield_buckets=False: (name, tensor) per tensor
            yield_buckets=True:  (payload: torch.Tensor, meta: MetaFrame) per bucket
        """
        if self.role != Role.RECEIVER:
            raise RuntimeError("Only receivers can call get_iterator()")
        for payload, meta in self._iter_received_frames():
            if not meta.tensor_specs:
                continue
            if yield_buckets:
                yield (payload, meta)
            else:
                for spec in meta.tensor_specs:
                    tensor_dtype = str_to_dtype(spec.dtype)
                    num_bytes = spec.numel() * tensor_dtype.itemsize
                    raw_bytes = payload[spec.offset : spec.offset + num_bytes]
                    tensor = raw_bytes.view(tensor_dtype).view(spec.shape).clone()
                    yield (spec.name, tensor)

    def get_byte_stats(self) -> ByteStats:
        return self._byte_stats.copy()

    def close(self) -> None:
        """Clean up resources."""
        logger.info("rank %d closing channel", self.rank)
        if self._pipeline_pending:
            self._wait_all_pipeline()
        if self._nccl_data_group is not None:
            dist.destroy_process_group(self._nccl_data_group)
            self._nccl_data_group = None
        if self._nccl_meta_group is not None:
            dist.destroy_process_group(self._nccl_meta_group)
            self._nccl_meta_group = None
        if self._gloo_group is not None:
            dist.destroy_process_group(self._gloo_group)
            self._gloo_group = None
        if self.role == Role.SENDER:
            if self.reuse_buffer:
                if any(self._ipc_assignments.values()) and torch.cuda.is_available():
                    torch.cuda.ipc_collect()
            else:
                torch.cuda.ipc_collect()

        # Clear internal state to prevent misuse after close
        self._buffer = None
        self._buffer_offset = 0
        self._pending_specs.clear()
        self._ipc_assignments.clear()
        self._nccl_receivers.clear()


def create_channel(
    master_addr: str,
    addr: str,
    gpu_id: int,
    world_size: int,
    rank: int,
    role: Role,
    src_rank: int,
    buffer_size_bytes: int = DEFAULT_BUCKET_BYTES,
    timeout: float = 300.0,
    gloo_port: int = 29500,
    device: str | torch.device | None = None,
    reuse_buffer: bool | None = None,
    mode: TransferMode | str | None = None,
) -> TransferMeshChannel:
    """Create and initialize a TransferMeshChannel.

    Args:
        master_addr: Rank 0 address for coordination
        addr: Local IP address
        gpu_id: Physical GPU index, used for topology/IPC routing
        world_size: Total participant count
        rank: This node's rank
        role: Role enum value (Role.SENDER or Role.RECEIVER)
        src_rank: Broadcast source rank
        buffer_size_bytes: Bucket size threshold
        timeout: Operation timeout in seconds
        gloo_port: TCP port for the Gloo TCPStore rendezvous

    Returns:
        Initialized TransferMeshChannel instance
    """
    channel = TransferMeshChannel(
        master_addr=master_addr,
        addr=addr,
        gpu_id=gpu_id,
        world_size=world_size,
        rank=rank,
        role=role,
        src_rank=src_rank,
        buffer_size_bytes=buffer_size_bytes,
        timeout=timeout,
        gloo_port=gloo_port,
        device=device,
        reuse_buffer=reuse_buffer,
        mode=mode,
    )

    channel.init_groups()

    return channel


# ---------------------------------------------------------------------------
# Process-local channel lifecycle
#
# Each process that imports this module maintains its own module-level channel.
# Use ``create_sender_channel(meta)`` or ``create_receiver_channel(meta)`` as
# the entry points: they create, recreate, or reuse the channel based on the
# ``recreate`` flag inside *meta*.
#
# Dynamically resolved (not needed in ChannelMeta):
#     addr: automatically obtained via HOST_IP env var or Ray
#     gpu_id: automatically obtained from CUDA_VISIBLE_DEVICES (physical index)
#     rank: rank_base + dist.get_rank()  (rank_base defaults to
#           engine_id * dist.get_world_size() when not supplied)
#           [+ train_world_size for receivers]
# ---------------------------------------------------------------------------


@dataclass
class ChannelMeta:
    """Configuration for creating / recreating a TransferMeshChannel.

    Required fields
    ---------------
    master_addr : str
        IP address of rank-0 used as the Gloo rendezvous point.
    world_size : int
        Total number of participants (senders + receivers).
    train_world_size : int
        Training world size, added to ``dist.get_rank()`` when computing
        the global rank so that inference ranks do not collide with training
        ranks.

    Optional fields
    ---------------
    recreate : bool
        If ``True``, close the existing process-local channel and create a
        fresh one.  Defaults to ``False``.
    buffer_size_bytes : int
        Bucket size threshold in bytes.  Defaults to 1 GiB; mode C on
        CUDA/NCCL splits it into two half-sized sender buffers.
    timeout : float
        Operation timeout in seconds.  Defaults to 300.0.
    gloo_port : int
        TCP port for the Gloo TCPStore rendezvous.  Defaults to 29500.
    local_ip : str or None
        If specified, use this IP directly instead of auto-detecting.
        Otherwise, detection order: HOST_IP env var → Ray.
    protocol_version : int
        TransferMesh protocol version.  Defaults to 1 so metadata JSON from
        legacy peers that lacks the field is treated as protocol version 1;
        delta rounds require version >= 2.
    sync_mode : SyncMode or str
        ``full`` or ``delta``.  Defaults to ``full``.
    delta_enabled : bool
        Explicit delta-sync feature switch.  Defaults to ``False`` so A/B
        baseline full rounds skip recording and control frames entirely.
    mode : TransferMode or str
        Explicit transport mode A/C, independent from ``delta_enabled``.
        ``A`` keeps legacy bucket allocation/discard/ipc_collect semantics;
        ``B`` reuses buckets without delta recording; ``C`` is the delta path.
    table_epoch / attempt_id / base_version / target_version / group_epoch : int
        Round identity carried in control frames and validated by the loader.
    engine_id : int
        Engine identifier.  Only used for logging and as the fallback rank base
        when ``rank_base`` is not supplied.
    rank_base : int or None
        Rank base for this engine.  ``None`` falls back to
        ``engine_id * dist.get_world_size()``, which only tiles correctly when
        every engine runs the same parallelism.
    """

    # --- required ---
    master_addr: str
    world_size: int
    train_world_size: int

    # --- optional ---
    engine_id: int = 0
    rank_base: int | None = None
    recreate: bool = False
    buffer_size_bytes: int = DEFAULT_BUCKET_BYTES  # 1 GiB total; C pipeline splits into 2*512 MiB
    timeout: float = 300.0
    gloo_port: int = 29500
    local_ip: str | None = None
    protocol_version: int = LEGACY_PROTOCOL_VERSION
    sync_mode: SyncMode = SyncMode.FULL
    delta_enabled: bool = False
    mode: TransferMode = TransferMode.A
    table_epoch: int = 0
    attempt_id: int = 0
    base_version: int = 0
    target_version: int = 0
    group_epoch: int = 0
    receiver_rules: dict | None = None
    force_full_reason: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.sync_mode, SyncMode):
            self.sync_mode = SyncMode(str(self.sync_mode))
        if not isinstance(self.mode, TransferMode):
            self.mode = TransferMode(str(self.mode).upper())
        if self.sync_mode is SyncMode.DELTA:
            if not self.delta_enabled:
                raise ProtocolError("DELTA ChannelMeta requires delta_enabled=True")
            if not supports_delta(self.protocol_version):
                raise ProtocolVersionError(
                    f"ChannelMeta protocol_version {self.protocol_version} cannot "
                    "request delta sync"
                )


_channel: TransferMeshChannel | None = None


def _get_physical_gpu_id() -> int:
    """Return the physical GPU device index visible to the current process.

    Ray actors set CUDA_VISIBLE_DEVICES to a single device, so
    ``torch.cuda.current_device()`` always returns 0 (the only visible device).
    We parse CUDA_VISIBLE_DEVICES to get the actual physical GPU id instead.
    Falls back to torch.cuda.current_device() when the variable is unset, cannot be
    parsed, or does not cover the local device index.
    """
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cuda_visible:
        try:
            # CUDA_VISIBLE_DEVICES may be "0,1,2" or just "3"
            local_idx = torch.cuda.current_device()
            ids = [int(x.strip()) for x in cuda_visible.split(",") if x.strip()]
            if ids and local_idx < len(ids):
                return ids[local_idx]
        except (ValueError, IndexError):
            pass
    return torch.cuda.current_device()


def _get_ip_from_ray() -> str | None:
    """Try to get local IP from Ray runtime.

    Ray is imported lazily so that this module stays importable in processes
    that never join a Ray cluster.
    """
    try:
        import ray

        return ray.util.get_node_ip_address()
    except Exception:
        return None


def _get_local_ip(local_ip: str | None) -> str:
    """Resolve local IP: use specified value, then env var HOST_IP, then Ray.

    Raises RuntimeError if all methods fail.
    """
    if local_ip:
        return local_ip

    ip = os.environ.get("HOST_IP")
    if ip:
        logger.info("Local IP resolved via HOST_IP env var: %s", ip)
        return ip

    ip = _get_ip_from_ray()
    if ip:
        logger.info("Local IP resolved via Ray: %s", ip)
        return ip

    raise RuntimeError(
        "Failed to resolve local IP address. "
        "Set ChannelMeta.local_ip explicitly, set HOST_IP env var, or ensure Ray is available."
    )


def _compute_rank(
    engine_id: int,
    train_world_size: int,
    role: Role,
    rank_base: int | None = None,
) -> int:
    """Compute the rank for the channel.

    Base rank: ``rank_base`` when given, else ``engine_id * dist.get_world_size()``.
    For receivers, train_world_size is added so that receiver ranks
    start after sender ranks and do not collide.

    - sender:   rank_base + dist.get_rank()
    - receiver: rank_base + dist.get_rank() + train_world_size

    The fallback formula assumes every engine has the same world size.
    """
    if not dist.is_initialized():
        raise RuntimeError(
            "torch.distributed is not initialized. "
            "This helper requires the caller to have already called dist.init_process_group()."
        )

    base = rank_base if rank_base is not None else engine_id * dist.get_world_size()
    rank = base + dist.get_rank()
    if role == Role.RECEIVER:
        rank += train_world_size
    return rank


def _get_or_recreate_channel(meta: ChannelMeta, role: Role) -> TransferMeshChannel:
    """Return a process-local TransferMeshChannel, creating or recreating as needed.

    Args:
        meta: A ``ChannelMeta`` instance describing the channel configuration.
            See ``ChannelMeta`` for field descriptions.
        role: ``Role.SENDER`` or ``Role.RECEIVER``.

        The following are resolved automatically:
            - addr: Local IP address.
            - gpu_id: Physical CUDA device index.
            - rank: Computed based on engine_id and dist.get_rank().

    Returns:
        An initialised TransferMeshChannel instance.
    """
    global _channel

    if meta.recreate and _channel is not None:
        logger.info("Recreating channel (closing existing instance).")
        _channel.close()
        _channel = None

    if _channel is not None and _channel.role != role:
        raise RuntimeError(
            f"Cached channel has role {_channel.role}, but {role} was requested. "
            f"Set recreate=True to close the existing channel first."
        )

    if (
        _channel is not None
        and not meta.recreate
        and getattr(_channel, "mode", None) != meta.mode
    ):
        logger.info(
            "Channel mode changed (%s -> %s); recreating channel.",
            getattr(_channel, "mode", None),
            meta.mode,
        )
        _channel.close()
        _channel = None

    if _channel is None:
        # Resolve dynamic fields
        addr = _get_local_ip(meta.local_ip)
        rank = _compute_rank(
            meta.engine_id, meta.train_world_size, role, meta.rank_base
        )
        gpu_id = _get_physical_gpu_id()

        _channel = create_channel(
            master_addr=meta.master_addr,
            addr=addr,
            gpu_id=gpu_id,
            world_size=meta.world_size,
            rank=rank,
            role=role,
            src_rank=0,  # TODO: make configurable if needed
            buffer_size_bytes=meta.buffer_size_bytes,
            timeout=meta.timeout,
            gloo_port=meta.gloo_port,
            mode=meta.mode,
            reuse_buffer=meta.mode is TransferMode.C,
        )
        logger.info(
            "Channel created (rank=%s, world_size=%s, rank_base=%s, role=%s, engine_id=%s, gpu_id=%s).",
            rank, meta.world_size, meta.rank_base, role, meta.engine_id, gpu_id
        )

    return _channel


def create_sender_channel(meta: ChannelMeta) -> TransferMeshChannel:
    """Create (or reuse) a process-local channel with ``Role.SENDER``."""
    return _get_or_recreate_channel(meta, Role.SENDER)


def create_receiver_channel(meta: ChannelMeta) -> TransferMeshChannel:
    """Create (or reuse) a process-local channel with ``Role.RECEIVER``."""
    return _get_or_recreate_channel(meta, Role.RECEIVER)
