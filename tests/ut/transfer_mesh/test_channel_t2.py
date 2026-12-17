"""Tests for T2 in-place delta bucket writes and dual-bucket ordering."""

from __future__ import annotations

import torch

from coda.delta_sync import bitmap
from coda.delta_sync.types import TensorEncoding
from coda.transfer_mesh import (
    ManifestEntry,
    RoundControl,
    SyncMode,
    manifest_digest,
)
from coda.transfer_mesh import channel as channel_module
from coda.transfer_mesh.channel import TransferMeshChannel
from coda.transfer_mesh.topology import Role


def _sender(buffer_size: int) -> TransferMeshChannel:
    return TransferMeshChannel(
        master_addr="127.0.0.1",
        addr="127.0.0.1",
        gpu_id=0,
        world_size=1,
        rank=0,
        role=Role.SENDER,
        src_rank=0,
        buffer_size_bytes=buffer_size,
        device="cpu",
        reuse_buffer=True,
        mode="C",
    )


def _control(tensors):
    entries = [
        ManifestEntry(i, name, tuple(t.shape), str(t.dtype))
        for i, (name, t) in enumerate(tensors)
    ]
    return RoundControl(
        sync_mode=SyncMode.DELTA,
        protocol_version=2,
        delta_enabled=True,
        table_epoch=0,
        attempt_id=0,
        base_version=0,
        target_version=1,
        group_epoch=0,
        manifest=entries,
        manifest_digest=manifest_digest(entries),
        plan=bytes([int(TensorEncoding.DELTA.value)] * len(entries)),
        tensor_count=len(entries),
    )


def _capture(ch):
    frames = []
    original = ch._flush_bucket

    def spy(is_end=False, aborted=False):
        payload = (
            ch._buffer[: ch._buffer_offset].clone()
            if ch._buffer is not None and ch._buffer_offset
            else torch.empty(0, dtype=torch.uint8)
        )
        frames.append(
            (payload, list(ch._pending_specs), bool(is_end), bool(aborted))
        )
        return original(is_end=is_end, aborted=aborted)

    ch._flush_bucket = spy
    return frames


def _decode_frame(payload, specs, tensors):
    by_id = {i: t for i, t in enumerate(tensors)}
    total = 0
    for spec in specs:
        tensor = by_id[spec.tensor_id]
        elem = tensor.element_size()
        bitmap_bytes = bitmap.packed_bytes(tensor.numel())
        b = payload[spec.bitmap_offset : spec.bitmap_offset + bitmap_bytes]
        v = payload[spec.value_offset : spec.value_offset + spec.value_count * elem]
        mask = bitmap.unpack_bools(b, tensor.numel())
        expected = tensor.reshape(-1)[mask].contiguous().view(torch.uint8)
        assert torch.equal(v, expected)
        total += bitmap_bytes + spec.value_count * elem
    assert total == payload.numel()


def test_send_delta_inplace_direct_bucket_bf16_fp32_and_two_buckets():
    for dtype in (torch.bfloat16, torch.float32):
        gen = torch.Generator().manual_seed(17)
        t0 = torch.randn(17, generator=gen).to(dtype)
        t1 = torch.randn(13, generator=gen).to(dtype)
        mask0 = torch.zeros(17, dtype=torch.bool)
        mask0[[1, 5, 9, 12, 16]] = True
        mask1 = torch.zeros(13, dtype=torch.bool)
        mask1[[0, 3, 4, 8, 10, 12]] = True
        p0, p1 = bitmap.pack_bools(mask0), bitmap.pack_bools(mask1)
        size0 = p0.numel() + 5 * t0.element_size()
        size1 = p1.numel() + 6 * t1.element_size()
        ch = _sender(max(size0, size1) + 2)
        frames = _capture(ch)
        ch.broadcast_round_control(_control([("a", t0), ("b", t1)]))
        ch.send_delta_inplace(
            tensor_id=0, name="a", tensor=t0, packed_bitmap=p0, value_count=5
        )
        ch.send_delta_inplace(
            tensor_id=1, name="b", tensor=t1, packed_bitmap=p1, value_count=6
        )
        ch.send_end()
        data_frames = [f for f in frames if f[0].numel() > 0]
        assert len(data_frames) == 2
        all_specs = []
        for payload, specs, is_end, aborted in frames:
            assert not aborted
            if specs:
                _decode_frame(payload, specs, [t0, t1])
                all_specs.extend(specs)
        assert [s.tensor_id for s in all_specs] == [0, 1]
        assert ch.get_byte_stats().frames == len(frames)


def test_send_delta_inplace_k_zero_k_all_and_oversized_temporary():
    t0 = torch.randn(24, dtype=torch.bfloat16)
    zero_packed = torch.zeros(3, dtype=torch.uint8)
    ch = _sender(8)  # smaller than tensor payload -> one-off temporary bucket
    frames = _capture(ch)
    ch.broadcast_round_control(_control([("a", t0)]))
    ch.send_delta_inplace(
        tensor_id=0, name="a", tensor=t0, packed_bitmap=zero_packed, value_count=0
    )
    ch.send_end()
    payload, specs, is_end, aborted = frames[0]
    assert not aborted and specs[0].value_count == 0
    assert payload.numel() == 3
    _decode_frame(payload, specs, [t0])

    t_all = torch.randn(9, dtype=torch.float32)
    all_packed = torch.full((2,), 0xFF, dtype=torch.uint8)
    ch2 = _sender(64)
    frames2 = _capture(ch2)
    ch2.broadcast_round_control(_control([("all", t_all)]))
    ch2.send_delta_inplace(
        tensor_id=0, name="all", tensor=t_all, packed_bitmap=all_packed, value_count=9
    )
    ch2.send_end()
    payload2, specs2, _, _ = frames2[0]
    _decode_frame(payload2, specs2, [t_all])
    assert specs2[0].value_count == 9


def test_dual_bucket_constants_and_frame_order_with_empty_end(monkeypatch):
    assert channel_module.DEFAULT_BUCKET_BYTES == 1024 * 1024 * 1024
    ch = _sender(32)
    assert ch._bucket_limit() == 32
    monkeypatch.setattr(ch, "_pipeline_capable", lambda: True)
    assert ch._bucket_limit() == 16
    monkeypatch.undo()
    ch = _sender(32)
    frames = _capture(ch)
    t = [torch.arange(4, dtype=torch.float32) + i for i in range(4)]
    ch.broadcast_round_control(_control([(f"w{i}", tensor) for i, tensor in enumerate(t)]))
    for i, tensor in enumerate(t):
        ch.send_full(tensor_id=i, name=f"w{i}", tensor=tensor)
    ch.send_end()
    # Two full buckets (32 bytes each) then an explicit empty end frame.
    assert [f[0].numel() for f in frames] == [32, 32, 0]
    assert [f[2] for f in frames] == [False, False, True]
    assert frames[-1][1] == []


def test_last_partial_bucket_flushed_with_end_flag():
    ch = _sender(32)
    frames = _capture(ch)
    t = [torch.arange(4, dtype=torch.float32) + i for i in range(3)]
    ch.broadcast_round_control(_control([(f"w{i}", tensor) for i, tensor in enumerate(t)]))
    for i, tensor in enumerate(t):
        ch.send_full(tensor_id=i, name=f"w{i}", tensor=tensor)
    ch.send_end()
    assert [f[0].numel() for f in frames] == [32, 16]
    assert [f[2] for f in frames] == [False, True]
    assert [len(f[1]) for f in frames] == [2, 1]
