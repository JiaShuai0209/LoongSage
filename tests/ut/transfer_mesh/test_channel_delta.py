"""CPU/gloo end-to-end tests for delta protocol frames and control broadcasts."""

from __future__ import annotations

import multiprocessing as mp
import queue as queue_module
import random
import socket
import time

import pytest
import torch

from coda.delta_sync import bitmap
from coda.delta_sync.types import TensorEncoding
from coda.transfer_mesh import (
    ManifestEntry,
    MetaFrame,
    ProtocolError,
    ProtocolVersionError,
    RoundControl,
    StaleAttemptError,
    SyncMode,
    TensorSpec,
    TransferMode,
    create_channel,
    manifest_digest,
    Role,
)
from coda.transfer_mesh.topology import RankInfo
from coda.transfer_mesh.channel import TransferMeshChannel


_USED_PORTS: set[int] = set()


def _free_port() -> int:
    rng = random.Random((time.time_ns() ^ (id(object()) & 0xFFFFFFFF)) & 0xFFFFFFFF)
    for _ in range(100):
        port = rng.randrange(20000, 50000)
        if port in _USED_PORTS:
            continue
        sockets = []
        try:
            for candidate in (port, port + 1, port + 2):
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.bind(("127.0.0.1", candidate))
                sockets.append(sock)
        except OSError:
            continue
        finally:
            for sock in sockets:
                sock.close()
        _USED_PORTS.add(port)
        return port
    raise RuntimeError("failed to allocate free port block")


def _sender_worker(port, queue, scenario, done_event):
    try:
        channel = create_channel(
            master_addr="127.0.0.1",
            addr="127.0.0.1",
            gpu_id=0,
            world_size=2,
            rank=0,
            role=Role.SENDER,
            src_rank=0,
            buffer_size_bytes=13,
            timeout=15.0,
            gloo_port=port,
            device="cpu",
            reuse_buffer=True,
        )
        manifest = [
            ManifestEntry(0, "a.weight", (4,), "torch.float32"),
            ManifestEntry(1, "b.weight", (8,), "torch.float32"),
        ]
        digest = manifest_digest(manifest)
        control = RoundControl(
            sync_mode=SyncMode.DELTA,
            protocol_version=2,
            table_epoch=5,
            attempt_id=2,
            base_version=7,
            target_version=8,
            manifest=manifest,
            manifest_digest=digest,
            plan=bytes([0, 1, 2]),
            tensor_count=3,
        )
        channel.broadcast_round_control(control)
        if scenario == "mismatch":
            assert done_event.wait(timeout=20)
            channel.close()
            queue.put({"ok": True})
            return
        full = torch.arange(4, dtype=torch.float32) + 10
        channel.send_full(tensor_id=0, name="a.weight", tensor=full)
        # Trigger a flush for the full tensor (32 bytes exactly).
        delta_tensor = torch.arange(8, dtype=torch.float32) + 100
        mask_bits = [1, 4, 6]
        mask = torch.zeros(8, dtype=torch.bool)
        mask[mask_bits] = True
        packed_bitmap = bitmap.pack_bools(mask)
        values = delta_tensor[mask]
        channel.send_delta(
            tensor_id=1,
            name="b.weight",
            tensor=delta_tensor,
            packed_bitmap=packed_bitmap,
            values=values,
        )
        channel.send_end()
        stats = channel.get_byte_stats()
        assert done_event.wait(timeout=20)
        channel.close()
        queue.put(
            {
                "ok": True,
                "stats": {
                    "delta": stats.delta_bytes,
                    "full": stats.full_bytes,
                    "skip": stats.skip_bytes,
                    "metadata": stats.metadata_bytes,
                    "control": stats.control_bytes,
                    "frames": stats.frames,
                },
            }
        )
    except Exception as exc:  # pragma: no cover
        import traceback

        queue.put({"ok": False, "error": str(exc), "tb": traceback.format_exc()})


def _receiver_worker(port, queue, scenario, expected_epoch, expected_digest, done_event):
    try:
        channel = create_channel(
            master_addr="127.0.0.1",
            addr="127.0.0.1",
            gpu_id=1,
            world_size=2,
            rank=1,
            role=Role.RECEIVER,
            src_rank=0,
            buffer_size_bytes=13,
            timeout=15.0,
            gloo_port=port,
            device="cpu",
            reuse_buffer=True,
        )
        manifest = [
            ManifestEntry(0, "a.weight", (4,), "torch.float32"),
            ManifestEntry(1, "b.weight", (8,), "torch.float32"),
        ]
        digest = manifest_digest(manifest)
        if scenario == "mismatch":
            with pytest.raises(ProtocolError):
                channel.receive_round_control(
                    expected_table_epoch=expected_epoch,
                    expected_manifest_digest=expected_digest,
                )
            done_event.set()
            channel.close()
            queue.put({"ok": True, "rejected": True})
            return
        control = channel.receive_round_control(
            expected_table_epoch=5,
            expected_manifest_digest=digest,
            expected_attempt_id=2,
            expected_sync_mode=SyncMode.DELTA,
        )
        frames = []
        for payload, meta in channel.iter_frames():
            specs = []
            for spec in meta.tensor_specs:
                item = {
                    "name": spec.name,
                    "tensor_id": spec.tensor_id,
                    "encoding": int(spec.encoding.value),
                    "bit_length": spec.bit_length,
                    "value_count": spec.value_count,
                    "bitmap_offset": spec.bitmap_offset,
                    "value_offset": spec.value_offset,
                    "payload_bytes": int(payload.numel()),
                }
                if spec.encoding is TensorEncoding.DELTA:
                    bbytes = payload[
                        spec.bitmap_offset : spec.bitmap_offset
                        + bitmap.packed_bytes(spec.bit_length)
                    ]
                    vbytes = payload[
                        spec.value_offset : spec.value_offset
                        + spec.value_count * 4
                    ]
                    item["mask"] = bitmap.unpack_bools(
                        bbytes.clone(), spec.bit_length
                    ).tolist()
                    item["values"] = (
                        vbytes.clone().view(torch.float32).tolist()
                    )
                elif spec.encoding is TensorEncoding.FULL:
                    raw = payload[
                        spec.value_offset : spec.value_offset
                        + spec.numel() * 4
                    ]
                    item["values"] = raw.clone().view(torch.float32).tolist()
                specs.append(item)
            frames.append(
                {
                    "is_end": meta.is_end,
                    "protocol_version": meta.protocol_version,
                    "sync_mode": meta.sync_mode.value,
                    "table_epoch": meta.table_epoch,
                    "attempt_id": meta.attempt_id,
                    "base_version": meta.base_version,
                    "target_version": meta.target_version,
                    "bucket_seq": meta.bucket_seq,
                    "payload_bytes": int(payload.numel()),
                    "specs": specs,
                }
            )
        done_event.set()
        channel.close()
        queue.put(
            {
                "ok": True,
                "control": {
                    "sync_mode": control.sync_mode.value,
                    "table_epoch": control.table_epoch,
                    "attempt_id": control.attempt_id,
                    "plan": list(control.plan),
                },
                "frames": frames,
            }
        )
    except Exception as exc:  # pragma: no cover
        import traceback

        queue.put({"ok": False, "error": str(exc), "tb": traceback.format_exc()})


def _wait_port(port: int, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.05)
    raise RuntimeError(f"port {port} did not open in {timeout}s")


def _run_both(scenario, expected_epoch=5, expected_digest="", timeout=30):
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    done_event = ctx.Event()
    sender = ctx.Process(
        target=_sender_worker, args=(port, q, scenario, done_event), daemon=True
    )
    receiver = ctx.Process(
        target=_receiver_worker,
        args=(port, q, scenario, expected_epoch, expected_digest, done_event),
        daemon=True,
    )
    sender.start()
    # Wait until the sender's channel TCPStore master listens before starting
    # the receiver, avoiding connect-before-bind races.
    try:
        _wait_port(port, timeout=15.0)
    except RuntimeError as exc:
        sender.kill()
        sender.join(timeout=5)
        pytest.fail(str(exc))
    receiver.start()
    results = []
    deadline = time.monotonic() + timeout
    try:
        while len(results) < 2:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                results.append(q.get(timeout=remaining))
            except queue_module.Empty:
                break
        if len(results) < 2:
            pytest.fail(
                f"channel test timed out scenario={scenario}, results={results}, "
                f"exitcodes={[sender.exitcode, receiver.exitcode]}"
            )
        for proc in (sender, receiver):
            proc.join(timeout=10)
            assert proc.exitcode == 0
    finally:
        for proc in (sender, receiver):
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
    for item in results:
        if not item.get("ok"):
            pytest.fail(f"worker failed: {item.get('error')}\n{item.get('tb')}")
    return results


def test_cpu_channel_frames_control_and_byte_stats():
    results = _run_both("frames")
    sender_result = next(r for r in results if "stats" in r)
    receiver_result = next(r for r in results if "frames" in r)
    stats = sender_result["stats"]
    # full tensor 4 * 4 bytes; delta tensor 1 bitmap byte + 3 * 4 value bytes.
    assert stats["full"] == 16
    assert stats["delta"] == 1 + 12
    assert stats["skip"] == 0
    assert stats["metadata"] > 0
    assert stats["control"] > 0
    assert stats["frames"] >= 2
    assert receiver_result["control"] == {
        "sync_mode": "delta",
        "table_epoch": 5,
        "attempt_id": 2,
        "plan": [0, 1, 2],
    }
    frames = receiver_result["frames"]
    assert frames[-1]["is_end"] is True
    assert frames[-1]["payload_bytes"] == 0
    assert frames[-1]["specs"] == []
    assert all(frame["sync_mode"] == "delta" for frame in frames)
    assert all(frame["table_epoch"] == 5 for frame in frames)
    all_specs = [spec for frame in frames for spec in frame["specs"]]
    assert len(all_specs) == 2
    full_spec = next(s for s in all_specs if s["encoding"] == TensorEncoding.FULL.value)
    assert full_spec["name"] == "a.weight"
    assert full_spec["tensor_id"] == 0
    assert full_spec["values"] == [10.0, 11.0, 12.0, 13.0]
    delta_spec = next(s for s in all_specs if s["encoding"] == TensorEncoding.DELTA.value)
    assert delta_spec["value_count"] == 3
    assert delta_spec["bit_length"] == 8
    assert delta_spec["mask"][1] and delta_spec["mask"][4] and delta_spec["mask"][6]
    assert delta_spec["values"] == [101.0, 104.0, 106.0]
    assert delta_spec["value_offset"] == delta_spec["bitmap_offset"] + 1


@pytest.mark.parametrize("which", ["epoch", "digest"])
def test_cpu_channel_control_mismatch_rejected(which):
    if which == "epoch":
        results = _run_both(
            "mismatch", expected_epoch=99, expected_digest=manifest_digest([
                ManifestEntry(0, "a.weight", (4,), "torch.float32"),
                ManifestEntry(1, "b.weight", (8,), "torch.float32"),
            ]),
        )
    else:
        results = _run_both(
            "mismatch", expected_epoch=5, expected_digest="bad-digest"
        )
    assert any(r.get("rejected") for r in results)


def test_iter_frames_rejects_stale_attempt_and_old_delta_protocol():
    ch = TransferMeshChannel.__new__(TransferMeshChannel)
    ch.role = Role.RECEIVER
    ch._received_control = None
    ch._receive_active = False
    ch._dirty = False
    frame = MetaFrame(
        is_end=True,
        tensor_specs=[],
        payload_numel=0,
        protocol_version=2,
        sync_mode=SyncMode.DELTA,
        attempt_id=7,
        table_epoch=3,
    )
    ch._iter_received_frames = lambda: iter(
        [(torch.empty(0, dtype=torch.uint8), frame)]
    )
    with pytest.raises(StaleAttemptError):
        list(ch.iter_frames(expected_attempt_id=6))
    # A legacy peer cannot silently send DELTA frames.
    old_frame = MetaFrame.__new__(MetaFrame)
    old_frame.__setstate__(
        {"is_end": True, "tensor_specs": [], "payload_numel": 0}
    )
    old_frame.__dict__["sync_mode"] = SyncMode.DELTA
    ch._iter_received_frames = lambda: iter(
        [(torch.empty(0, dtype=torch.uint8), old_frame)]
    )
    with pytest.raises(ProtocolError):
        list(ch.iter_frames())

def test_channel_reuses_bucket_buffer_after_flush():
    ch = TransferMeshChannel(
        master_addr="127.0.0.1",
        addr="127.0.0.1",
        gpu_id=0,
        world_size=2,
        rank=0,
        role=Role.SENDER,
        src_rank=0,
        buffer_size_bytes=16,
        device="cpu",
        reuse_buffer=True,
    )
    ch.send(("w1", torch.arange(4, dtype=torch.float32)))
    first_buffer = ch._buffer
    assert first_buffer is not None and first_buffer.numel() == 16
    assert ch._buffer_offset == 0
    assert ch.get_byte_stats().full_bytes == 16
    ch.send(("w2", torch.arange(4, dtype=torch.float32)))
    assert ch._buffer is first_buffer
    assert ch.get_byte_stats().frames == 2

def _manual_sender(reuse_buffer=True):
    ch = TransferMeshChannel(
        master_addr="127.0.0.1",
        addr="127.0.0.1",
        gpu_id=0,
        world_size=2,
        rank=0,
        role=Role.SENDER,
        src_rank=0,
        buffer_size_bytes=8,
        device="cpu",
        reuse_buffer=reuse_buffer,
    )
    return ch


def _capture_buckets(ch):
    buckets = []
    original = ch._flush_bucket

    def spy(is_end=False, aborted=False):
        buckets.append((is_end, ch._buffer_offset, aborted))
        return original(is_end=is_end, aborted=aborted)

    ch._flush_bucket = spy
    return buckets


def test_a_path_bucket_boundaries_discard_and_ipc_collect(monkeypatch):
    collect_calls = []
    monkeypatch.setattr(
        torch.cuda, "ipc_collect", lambda: collect_calls.append(1)
    )
    for reuse_buffer in (False, True):
        collect_calls.clear()
        ch = _manual_sender(reuse_buffer=reuse_buffer)
        buckets = _capture_buckets(ch)
        tensors = [
            torch.zeros(16, dtype=torch.uint8),
            torch.zeros(6, dtype=torch.uint8),
            torch.zeros(6, dtype=torch.uint8),
        ]
        for index, tensor in enumerate(tensors):
            ch.send((f"t{index}", tensor))
        ch.send(None, flush=True)
        assert [offset for _is_end, offset, _abort in buckets] == [16, 6, 6]
        assert buckets[-1][0] is True
        if not reuse_buffer:
            # A path matches the legacy baseline: discard after every flush and
            # call ipc_collect on every flush even without IPC receivers.
            assert len(collect_calls) == 3
            assert ch._buffer is None
        else:
            # B/C keeps the normal bucket budget (8 bytes), never the transient
            # oversized buffer, and does not call ipc_collect without IPC.
            assert collect_calls == []
            assert ch._buffer is not None and ch._buffer.numel() == 8


def test_channel_round_lifecycle_clears_context_and_rejects_dirty_reuse():
    ch = _manual_sender(reuse_buffer=True)
    metas = []
    ch._nccl_receivers = [1]
    ch._ipc_assignments = {0: []}
    ch._broadcast_nccl_metadata = lambda meta, serialized=None: metas.append(meta)
    ch._send_nccl = lambda tensor: None
    entries = [ManifestEntry(0, "w", (4,), "torch.float32")]
    digest = manifest_digest(entries)
    control = RoundControl(
        sync_mode=SyncMode.DELTA,
        protocol_version=2,
        delta_enabled=True,
        table_epoch=1,
        attempt_id=7,
        base_version=1,
        target_version=2,
        group_epoch=3,
        manifest=entries,
        manifest_digest=digest,
        plan=bytes([1]),
        tensor_count=1,
    )
    ch.buffer_size_bytes = 64
    ch.broadcast_round_control(control)
    with pytest.raises(ProtocolError):
        ch.broadcast_round_control(control)
    tensor = torch.arange(4, dtype=torch.float32)
    mask = torch.tensor([True, False, True, False])
    ch.send_delta(
        tensor_id=0,
        name="w",
        tensor=tensor,
        packed_bitmap=bitmap.pack_bools(mask),
        values=tensor[mask],
    )
    ch.send_end()
    assert ch._round_control is None and ch._bucket_seq == 0
    assert not ch._round_active
    assert len(metas) == 1
    assert metas[0].is_end and metas[0].sync_mode is SyncMode.DELTA
    assert metas[0].attempt_id == 7 and metas[0].bucket_seq == 0
    # Legacy send after a finished v2 round must not inherit stale state.
    ch.send(("x", torch.zeros(2, dtype=torch.float32)))
    ch.send(None, flush=True)
    legacy = metas[-1]
    assert legacy.protocol_version == 1
    assert legacy.sync_mode is SyncMode.FULL
    assert legacy.attempt_id == 0 and legacy.base_version == 0
    assert legacy.target_version == 0 and legacy.group_epoch == 0
    assert legacy.bucket_seq == 0
    assert legacy.is_end is True
    # Abort marks the channel dirty; reuse is forbidden.
    ch.broadcast_round_control(control)
    ch.send_abort("boom")
    assert metas[-1].aborted is True and metas[-1].is_end is True
    assert ch._dirty is True
    with pytest.raises(ProtocolError):
        ch.send(("x", torch.zeros(2, dtype=torch.float32)))
    with pytest.raises(ProtocolError):
        ch.broadcast_round_control(control)


def test_round_control_validation_full_digest_manifest_and_delta_plan():
    ch = _manual_sender(reuse_buffer=True)
    entry = ManifestEntry(0, "w", (4,), "torch.float32")
    digest = manifest_digest([entry])
    # FULL without digest / wrong digest / bad order / duplicate names.
    with pytest.raises(ProtocolError, match="manifest_digest"):
        ch.broadcast_round_control(
            RoundControl(
                sync_mode=SyncMode.FULL,
                protocol_version=2,
                manifest=[entry],
                manifest_digest="",
            )
        )
    with pytest.raises(ProtocolError, match="digest"):
        ch.broadcast_round_control(
            RoundControl(
                sync_mode=SyncMode.FULL,
                protocol_version=2,
                manifest=[entry],
                manifest_digest="bad",
            )
        )
    permuted = [
        ManifestEntry(1, "a", (4,), "torch.float32"),
        ManifestEntry(0, "b", (4,), "torch.float32"),
    ]
    with pytest.raises(ProtocolError, match="contiguous|order"):
        ch.broadcast_round_control(
            RoundControl(
                sync_mode=SyncMode.FULL,
                protocol_version=2,
                manifest=permuted,
                manifest_digest=manifest_digest(permuted),
            )
        )
    duplicate = [
        ManifestEntry(0, "w", (4,), "torch.float32"),
        ManifestEntry(1, "w", (4,), "torch.float32"),
    ]
    with pytest.raises(ProtocolError, match="duplicate"):
        ch.broadcast_round_control(
            RoundControl(
                sync_mode=SyncMode.FULL,
                protocol_version=2,
                manifest=duplicate,
                manifest_digest=manifest_digest(duplicate),
            )
        )
    # Delta plan length and encoding values are validated.
    with pytest.raises(ProtocolError):
        RoundControl(
            sync_mode=SyncMode.DELTA,
            protocol_version=2,
            delta_enabled=True,
            manifest_digest=digest,
            plan=bytes([1]),
            tensor_count=2,
        )
    with pytest.raises(ProtocolError):
        RoundControl(
            sync_mode=SyncMode.DELTA,
            protocol_version=2,
            delta_enabled=True,
            manifest_digest=digest,
            plan=bytes([9]),
            tensor_count=1,
        )


def test_channel_rejects_mixed_or_old_protocol_versions(monkeypatch):
    import coda.transfer_mesh.channel as channel_mod

    for versions in ([2, 1], [1, 1]):
        ch = _manual_sender(reuse_buffer=True)
        ch._create_pg = lambda *args, **kwargs: object()

        def fake_gather(out, my_info, group=None, _versions=versions):
            out[:] = [
                RankInfo(
                    rank=index,
                    gpu_id=index,
                    ip="127.0.0.1",
                    role=Role.SENDER,
                    protocol_version=version,
                )
                for index, version in enumerate(_versions)
            ]

        monkeypatch.setattr(
            channel_mod.dist, "all_gather_object", fake_gather
        )
        with pytest.raises(ProtocolVersionError, match="protocol versions"):
            ch.init_groups()


def _manual_receiver_control():
    entries = [ManifestEntry(0, "w", (4,), "torch.float32")]
    return RoundControl(
        sync_mode=SyncMode.DELTA,
        protocol_version=2,
        delta_enabled=True,
        table_epoch=5,
        attempt_id=4,
        base_version=2,
        target_version=3,
        group_epoch=2,
        manifest_digest=manifest_digest(entries),
        plan=bytes([1]),
        tensor_count=1,
    )


def test_iter_frames_rejects_frame_identity_seq_and_missing_end():
    def make_channel(frames):
        ch = TransferMeshChannel.__new__(TransferMeshChannel)
        ch.role = Role.RECEIVER
        ch._received_control = _manual_receiver_control()
        ch._receive_active = True
        ch._dirty = False
        ch._iter_received_frames = lambda: iter(frames)
        return ch

    def frame(**overrides):
        defaults = dict(
            is_end=True,
            tensor_specs=[],
            payload_numel=0,
            protocol_version=2,
            sync_mode=SyncMode.DELTA,
            table_epoch=5,
            attempt_id=4,
            base_version=2,
            target_version=3,
            group_epoch=2,
            bucket_seq=0,
        )
        defaults.update(overrides)
        return (
            torch.empty(0, dtype=torch.uint8),
            MetaFrame(**defaults),
        )

    with pytest.raises(ProtocolError, match="protocol_version"):
        list(make_channel([frame(protocol_version=3)]).iter_frames())
    with pytest.raises(ProtocolError, match="base_version"):
        list(make_channel([frame(base_version=99)]).iter_frames())
    with pytest.raises(ProtocolError, match="target_version"):
        list(make_channel([frame(target_version=99)]).iter_frames())
    with pytest.raises(ProtocolError, match="group_epoch"):
        list(make_channel([frame(group_epoch=77)]).iter_frames())
    with pytest.raises(ProtocolError, match="bucket_seq"):
        list(make_channel([frame(bucket_seq=88)]).iter_frames())
    with pytest.raises(ProtocolError, match="end frame"):
        list(make_channel([frame(is_end=False)]).iter_frames())
    # Valid two-frame sequence (data + end) passes.
    frames = [
        frame(is_end=False, bucket_seq=0),
        frame(is_end=True, bucket_seq=1),
    ]
    yielded = list(make_channel(frames).iter_frames())
    assert len(yielded) == 2 and yielded[-1][1].is_end

def test_iter_frames_aborted_frame_marks_channel_dirty():
    ch = TransferMeshChannel.__new__(TransferMeshChannel)
    ch.role = Role.RECEIVER
    ch._received_control = _manual_receiver_control()
    ch._receive_active = True
    ch._dirty = False
    frame = MetaFrame(
        is_end=True,
        tensor_specs=[],
        payload_numel=0,
        protocol_version=2,
        sync_mode=SyncMode.DELTA,
        table_epoch=5,
        attempt_id=4,
        base_version=2,
        target_version=3,
        group_epoch=2,
        bucket_seq=0,
        aborted=True,
        abort_reason="sender failed",
    )
    ch._iter_received_frames = lambda: iter(
        [(torch.empty(0, dtype=torch.uint8), frame)]
    )
    with pytest.raises(ProtocolError, match="aborted"):
        list(ch.iter_frames())
    assert ch._dirty is True
    with pytest.raises(ProtocolError, match="dirty"):
        list(ch.iter_frames())

def test_iter_frames_without_manifest_rejects_short_bit_length_spec():
    ch = TransferMeshChannel.__new__(TransferMeshChannel)
    ch.role = Role.RECEIVER
    ch._received_control = _manual_receiver_control()
    ch._receive_active = True
    ch._dirty = False
    payload = torch.zeros(5, dtype=torch.uint8)
    spec = TensorSpec(
        name="w",
        shape=(4, 4),
        offset=0,
        dtype="torch.float32",
        tensor_id=0,
        encoding=TensorEncoding.DELTA,
        bit_length=8,
        value_count=1,
        bitmap_offset=0,
        value_offset=1,
    )
    frame = MetaFrame(
        is_end=True,
        tensor_specs=[spec],
        payload_numel=5,
        protocol_version=2,
        sync_mode=SyncMode.DELTA,
        table_epoch=5,
        attempt_id=4,
        base_version=2,
        target_version=3,
        group_epoch=2,
        bucket_seq=0,
    )
    ch._iter_received_frames = lambda: iter([(payload, frame)])
    with pytest.raises(ProtocolError, match="bit_length"):
        list(ch.iter_frames())


def test_factory_explicit_mode_independent_of_delta_enabled(monkeypatch):
    import coda.transfer_mesh.channel as channel_mod

    monkeypatch.setattr(channel_mod, "_channel", None)
    monkeypatch.setattr(
        channel_mod.TransferMeshChannel, "init_groups", lambda self: None
    )
    monkeypatch.setattr(
        channel_mod.TransferMeshChannel, "close", lambda self: None
    )
    monkeypatch.setattr(channel_mod, "_get_local_ip", lambda local_ip: "127.0.0.1")
    monkeypatch.setattr(channel_mod, "_get_physical_gpu_id", lambda: 0)
    monkeypatch.setattr(channel_mod, "_compute_rank", lambda *a, **k: 0)
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)

    meta_b = channel_mod.ChannelMeta(
        master_addr="127.0.0.1",
        world_size=2,
        train_world_size=1,
        mode=TransferMode.B,
        delta_enabled=False,
        protocol_version=1,
    )
    channel_b = channel_mod.create_sender_channel(meta_b)
    assert channel_b.mode is TransferMode.B
    assert channel_b.reuse_buffer is True

    meta_a = channel_mod.ChannelMeta(
        master_addr="127.0.0.1",
        world_size=2,
        train_world_size=1,
        mode=TransferMode.A,
        delta_enabled=False,
        protocol_version=1,
    )
    channel_a = channel_mod.create_sender_channel(meta_a)
    assert channel_a is not channel_b
    assert channel_a.mode is TransferMode.A
    assert channel_a.reuse_buffer is False

    meta_c = channel_mod.ChannelMeta(
        master_addr="127.0.0.1",
        world_size=2,
        train_world_size=1,
        mode=TransferMode.C,
        delta_enabled=False,
        protocol_version=1,
    )
    channel_c = channel_mod.create_sender_channel(meta_c)
    assert channel_c is not channel_a
    assert channel_c.mode is TransferMode.C
    assert channel_c.reuse_buffer is True
