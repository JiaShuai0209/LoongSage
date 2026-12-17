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
    RoundControl,
    StaleAttemptError,
    SyncMode,
    TensorSpec,
    create_channel,
    manifest_digest,
    Role,
)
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
    # Give the sender process a head start to bind the TCPStore master port.
    time.sleep(0.15)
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
        buffer_size_bytes=8,
        device="cpu",
    )
    ch.send_full(tensor_id=1, name="w1", tensor=torch.arange(4, dtype=torch.float32))
    first_buffer = ch._buffer
    assert first_buffer is not None and first_buffer.numel() == 16
    assert ch._buffer_offset == 0
    assert ch.get_byte_stats().full_bytes == 16
    ch.send_full(tensor_id=2, name="w2", tensor=torch.arange(4, dtype=torch.float32))
    assert ch._buffer is first_buffer
    assert ch.get_byte_stats().frames == 2

