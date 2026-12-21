"""Multi-rank gloo test for streaming pack -> channel broadcast -> fake model."""

from __future__ import annotations

import multiprocessing as mp
import queue as queue_module
import random
import os
import socket
import time

import pytest
import torch
import torch.distributed as dist

from coda.backends.sglang.direct_write import apply_stream, record_full_load
from coda.delta_sync import bitmap
from coda.delta_sync.contribution import (
    ContributionTableBuilder,
    sharded_regions,
)
from coda.delta_sync.pack import StreamingBitmapSource, StreamingWeightPacker
from coda.delta_sync.plan import (
    all_reduce_decision_inputs,
    build_plan,
    count_local_changes,
    groups_from_table,
)
from coda.delta_sync.tracker import DeltaBitmapTracker, ShardEntry
from coda.delta_sync.types import FullSendReason, TensorEncoding
from coda.transfer_mesh import (
    ManifestEntry,
    Role,
    RoundControl,
    SyncMode,
    create_channel,
    manifest_digest,
)
from tests.ut.backends.sglang._fake_sglang_model import (
    MANIFEST_ENTRIES,
    STATIC_EXCLUDED,
    FakeSGLangModel,
    FakeSGLangModelV4,
    clone_sources,
    make_fake_sources,
    sources_to_dict,
)

TABLE_EPOCH = 11
ATTEMPT_ID = 5
WINDOW_BYTES = 1

# Local changed bit indices per tensor per training rank.  With shard_dim=0
# TP=2 these map linearly to HF flat offsets rank*local_numel + bit.
LOCAL_CHANGES = {
    0: {0: [0, 5], 2: [0, 7], 3: [0]},  # col, embed, compressor.wkv
    1: {0: [1, 6], 2: [3, 19]},  # col, embed; wgate stays unchanged
}
NON_STATIC_IDS = (0, 1, 2, 3, 4)  # rewrite.weight (id 5) is static FULL


class _SplitOptimizer(torch.optim.Optimizer):
    def __init__(self, params):
        super().__init__(params, {"lr": 0.0})
        self.updates: dict[int, torch.Tensor] = {}

    def step(self, closure=None):
        with torch.no_grad():
            for group in self.param_groups:
                for param in group["params"]:
                    delta = self.updates.pop(id(param), None)
                    if delta is not None:
                        param.add_(delta)
        return None


def _allocate_ports(span: int = 5):
    rng = random.Random(
        (time.time_ns() ^ (id(object()) & 0xFFFFFFFF)) & 0xFFFFFFFF
    )
    for _ in range(100):
        base = rng.randrange(20000, 50000 - span)
        sockets = []
        ok = True
        try:
            for offset in range(span):
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.bind(("127.0.0.1", base + offset))
                sockets.append(sock)
        except OSError:
            ok = False
        finally:
            for sock in sockets:
                sock.close()
        if ok:
            return base
    raise RuntimeError("failed to allocate port block")


def _wait_port(port: int, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.05)
    raise RuntimeError(f"port {port} did not open in {timeout}s")


def _changed_offsets():
    offsets: dict[int, list[int]] = {tid: [] for tid in MANIFEST_ENTRIES_BY_NAME}
    for rank, per_tensor in LOCAL_CHANGES.items():
        for tid, local_bits in per_tensor.items():
            entry = MANIFEST_ENTRIES[tid]
            local_numel = entry.shape[0] * entry.shape[1] // 2
            for bit in local_bits:
                offsets[tid].append(rank * local_numel + bit)
    return offsets


MANIFEST_ENTRIES_BY_NAME = {entry.tensor_id: entry for entry in MANIFEST_ENTRIES}


def _make_v0_v1():
    v0 = make_fake_sources(seed=17)
    v1 = clone_sources(v0)
    v1_map = sources_to_dict(v1)
    for tid, offsets in _changed_offsets().items():
        name = MANIFEST_ENTRIES[tid].hf_name
        flat = v1_map[name].reshape(-1)
        for offset in offsets:
            flat[offset] = flat[offset] + 100.0 + offset
    return v0, v1


def _build_tracker_and_table(rank: int):
    # Build local optimizer shards in table tensor order.
    params = []
    entries = []
    cursors = [0, 0]
    local_ranges = {0: [], 1: []}
    for entry in MANIFEST_ENTRIES:
        if entry.tensor_id not in NON_STATIC_IDS:
            continue
        numel = entry.shape[0] * entry.shape[1]
        local_numel = numel // 2
        offsets = {}
        for r in (0, 1):
            start = cursors[r]
            offsets[r] = start
            cursors[r] += local_numel
            local_ranges[r].append((start, start + local_numel))
        if rank in (0, 1):
            # Same shape on both ranks; only local rank's tensor is tracked.
            param = torch.nn.Parameter(
                torch.zeros(local_numel, dtype=torch.float32)
            )
            params.append(param)
            entries.append(
                ShardEntry(
                    shard_id=entry.tensor_id,
                    optimizer_shard=param,
                    gbuf_idx=0,
                    bucket_id=0,
                    gbuf_local_range=(
                        offsets[rank],
                        offsets[rank] + local_numel,
                    ),
                    param_range=(0, local_numel),
                    view_dtype=torch.int32,
                )
            )
    builder = ContributionTableBuilder()
    for entry in MANIFEST_ENTRIES:
        if entry.tensor_id not in NON_STATIC_IDS:
            builder.add_tensor(
                entry.hf_name,
                entry.shape,
                torch.float32,
                full_send_reason=FullSendReason.NOT_COUNTABLE,
            )
            continue
        group_ids = (
            ("compressor",) if entry.hf_name.startswith("compressor.") else ()
        )
        tid = builder.add_tensor(
            entry.hf_name, entry.shape, torch.float32, group_ids=group_ids
        )
        assert tid == entry.tensor_id
        for r in (0, 1):
            start, end = local_ranges[r][tid]
            regions = sharded_regions(
                rank=r,
                local_bit_offset=start,
                hf_shape=entry.shape,
                shard_dim=0,
                tp_rank=r,
                tp_size=2,
            )
            builder.add_regions(tid, regions)
    if rank in (0, 1):
        optimizer = _SplitOptimizer(params)
        tracker = DeltaBitmapTracker(
            optimizer,
            entries,
            bucket_bit_lengths={(0, 0): cursors[rank]},
        ).attach()
        tracker.begin_step()
        for entry, param in zip(entries, params):
            changed = LOCAL_CHANGES[rank].get(entry.shard_id)
            if changed:
                delta = torch.zeros_like(param)
                delta[torch.tensor(changed, dtype=torch.long)] = 1.0
                optimizer.updates[id(param)] = delta
        optimizer.step()
        tracker.end_step(True)
        assert not tracker.round_invalidated
        table = builder.build(
            local_bit_lengths={0: cursors[0], 1: cursors[1]},
            local_valid_ranges={
                r: tuple(tracker.shard_local_ranges.values()) for r in (0, 1)
            },
        )
        return table, tracker
    table = builder.build(
        local_bit_lengths={0: cursors[0], 1: cursors[1]},
        local_valid_ranges={r: tuple(local_ranges[r]) for r in (0, 1)},
    )
    return table, None


def _state_bytes(model):
    result = {}
    for name, param in model.named_parameters():
        result[name] = param.detach().cpu().contiguous().reshape(-1).view(torch.uint8).clone()
    for name, buf in model.named_buffers():
        result[f"buffer:{name}"] = buf.detach().cpu().contiguous().reshape(-1).view(torch.uint8).clone()
    return result


def _training_worker(rank: int, dist_file: str, channel_port: int, done_event, queue):
    try:
        channel = create_channel(
            master_addr="127.0.0.1",
            addr="127.0.0.1",
            gpu_id=rank,
            world_size=3,
            rank=rank,
            role=Role.SENDER,
            src_rank=0,
            buffer_size_bytes=16,
            timeout=30.0,
            gloo_port=channel_port,
            device="cpu",
            reuse_buffer=True,
        )
        dist.init_process_group(
            "gloo",
            init_method=f"file://{dist_file}",
            rank=rank,
            world_size=3,
        )
        dist.barrier()
        training_group = dist.new_group(ranks=[0, 1])
        # Warm up the training subgroup with one full-group collective.
        dist.barrier(group=training_group)
        table, tracker = _build_tracker_and_table(rank)
        local_counts = count_local_changes(table, rank, tracker.rank_bitmap)
        decision = all_reduce_decision_inputs(
            table,
            local_counts,
            torch.zeros(len(MANIFEST_ENTRIES), dtype=torch.bool),
            False,
            group=training_group,
        )
        plan = build_plan(
            table,
            decision.changed_counts,
            decision.full_flags,
            round_invalidated=decision.round_invalidated,
            groups=groups_from_table(table),
            table_epoch=TABLE_EPOCH,
            attempt_id=ATTEMPT_ID,
            base_version=0,
        )
        assert plan.encoding_for(0) is TensorEncoding.DELTA
        assert plan.encoding_for(1) is TensorEncoding.SKIP
        assert plan.encoding_for(2) is TensorEncoding.DELTA
        assert plan.encoding_for(3) is TensorEncoding.FULL
        assert plan.encoding_for(4) is TensorEncoding.FULL
        assert plan.encoding_for(5) is TensorEncoding.FULL

        _v0, v1 = _make_v0_v1()
        v1_map = sources_to_dict(v1)
        source = StreamingBitmapSource(
            table,
            plan,
            tracker.rank_bitmap,
            rank=rank,
            world_size=2,
            reorder_rank=0,
            group=training_group,
            window_bytes=WINDOW_BYTES,
            tile_bits=8,
        )
        control = RoundControl(
            sync_mode=SyncMode.DELTA,
            protocol_version=3,
            table_epoch=TABLE_EPOCH,
            attempt_id=ATTEMPT_ID,
            base_version=0,
            target_version=1,
            manifest=list(MANIFEST_ENTRIES),
            manifest_digest=manifest_digest(MANIFEST_ENTRIES),
            plan=plan.encodings_bytes(),
            tensor_count=len(MANIFEST_ENTRIES),
        )
        packer = StreamingWeightPacker(
            table,
            plan,
            source,
            channel,
            broadcast_source=(rank == 0),
            control=control,
        )
        exported = [
            (entry.hf_name, v1_map[entry.hf_name])
            for entry in MANIFEST_ENTRIES
        ]
        stats = packer.run(exported)
        assert done_event.wait(timeout=30)
        dist.barrier()
        result = {
            "rank": rank,
            "ok": True,
            "stats": {
                "delta_bytes": stats.delta_payload_bytes,
                "full_bytes": stats.full_bytes,
                "skip": stats.skip_tensors,
            },
            "peak_resident_bitmap_bits": source.peak_resident_bitmap_bits,
            "max_tensor_bitmap_bits": source.max_tensor_bitmap_bits,
            "max_window_payload_bits": source.max_window_payload_bits,
            "peak_resident_bitmap_bytes": source.peak_resident_bitmap_bytes,
            "max_tensor_bitmap_bytes": source.max_tensor_bitmap_bytes,
            "channel_stats": {
                "delta": channel.get_byte_stats().delta_bytes,
                "full": channel.get_byte_stats().full_bytes,
                "skip": channel.get_byte_stats().skip_bytes,
            },
        }
        channel.close()
        dist.destroy_process_group()
        queue.put(result)
    except Exception as exc:  # pragma: no cover
        import traceback

        queue.put({"rank": rank, "ok": False, "error": str(exc), "tb": traceback.format_exc()})


def _receiver_worker(rank: int, dist_file: str, channel_port: int, done_event, queue):
    try:
        channel = create_channel(
            master_addr="127.0.0.1",
            addr="127.0.0.1",
            gpu_id=rank,
            world_size=3,
            rank=rank,
            role=Role.RECEIVER,
            src_rank=0,
            buffer_size_bytes=16,
            timeout=30.0,
            gloo_port=channel_port,
            device="cpu",
            reuse_buffer=True,
        )
        dist.init_process_group(
            "gloo",
            init_method=f"file://{dist_file}",
            rank=rank,
            world_size=3,
        )
        dist.barrier()
        # All default-group ranks participate in new_group creation; receiver
        # is not a member of the training subgroup.
        dist.new_group(ranks=[0, 1])
        v0, v1 = _make_v0_v1()
        model = FakeSGLangModelV4(tp_rank=0, tp_size=2)
        recording = record_full_load(
            model,
            v0,
            manifest=MANIFEST_ENTRIES,
            table_epoch=TABLE_EPOCH,
            static_excluded=STATIC_EXCLUDED,
            expected_device="cpu",
        )
        assert recording.coverage_ok, recording.invalid_reasons
        assert recording.load_calls_post_load is True
        before_post = model.post_load_calls
        control = channel.receive_round_control(
            expected_table_epoch=TABLE_EPOCH,
            expected_manifest_digest=recording.manifest_digest,
            expected_sync_mode=SyncMode.DELTA,
        )
        frames = channel.iter_frames(
            expected_attempt_id=ATTEMPT_ID,
            expected_table_epoch=TABLE_EPOCH,
            expected_sync_mode=SyncMode.DELTA,
        )
        apply_result = apply_stream(
            model,
            frames,
            recording,
            control=control,
            expected_device="cpu",
        )
        assert model.post_load_calls == before_post + 1
        reference = FakeSGLangModelV4(tp_rank=0, tp_size=2)
        reference.load_weights(v1)
        received_state = _state_bytes(model)
        reference_state = _state_bytes(reference)
        for name, raw in reference_state.items():
            assert torch.equal(received_state[name], raw), f"mismatch in {name}"
        done_event.set()
        dist.barrier()
        payload = {
            "rank": rank,
            "ok": True,
            "direct_ops": apply_result.direct_ops,
            "loader_tensors": apply_result.loader_tensors,
            "post_load": apply_result.post_load_weights_called,
        }
        channel.close()
        dist.destroy_process_group()
        queue.put(payload)
    except Exception as exc:  # pragma: no cover
        import traceback

        done_event.set()
        queue.put({"rank": rank, "ok": False, "error": str(exc), "tb": traceback.format_exc()})


def test_streaming_pack_broadcast_apply_matches_full_reload_gloo():
    base = _allocate_ports(span=5)
    # channel uses base+1, base+2, base+3
    channel_port = base + 1
    dist_file = os.path.join(
        "/private/tmp", f"dsync_pipeline_dist_{base}_{os.getpid()}"
    )
    if os.path.exists(dist_file):
        os.unlink(dist_file)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    done_event = ctx.Event()
    procs = []
    sender0 = ctx.Process(
        target=_training_worker,
        args=(0, dist_file, channel_port, done_event, q),
        daemon=True,
    )
    sender0.start()
    try:
        _wait_port(channel_port, timeout=15.0)
    except RuntimeError as exc:
        sender0.kill()
        sender0.join(timeout=5)
        pytest.fail(str(exc))
    for rank in (1, 2):
        target = _training_worker if rank == 1 else _receiver_worker
        proc = ctx.Process(
            target=target,
            args=(rank, dist_file, channel_port, done_event, q),
            daemon=True,
        )
        procs.append(proc)
        proc.start()
    procs.insert(0, sender0)
    results = []
    deadline = time.monotonic() + 60
    try:
        while len(results) < 3 and time.monotonic() < deadline:
            try:
                results.append(q.get(timeout=max(0.1, deadline - time.monotonic())))
            except queue_module.Empty:
                break
        if len(results) < 3:
            pytest.fail(
                f"streaming pipeline timed out; results={results}, "
                f"exitcodes={[p.exitcode for p in procs]}"
            )
        for proc in procs:
            proc.join(timeout=15)
            assert proc.exitcode == 0
    finally:
        done_event.set()
        for proc in procs:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
        if os.path.exists(dist_file):
            try:
                os.unlink(dist_file)
            except OSError:
                pass
    for item in results:
        if not item.get("ok"):
            pytest.fail(
                f"worker rank {item.get('rank')} failed: {item.get('error')}\n"
                f"{item.get('tb')}"
            )
    training0 = next(r for r in results if r["rank"] == 0)
    sender1 = next(r for r in results if r["rank"] == 1)
    receiver = next(r for r in results if r["rank"] == 2)
    # Resident HF bitmap never exceeds one tensor bitmap + one window.
    assert training0["peak_resident_bitmap_bits"] <= (
        training0["max_tensor_bitmap_bits"] + WINDOW_BYTES * 8
    )
    assert training0["peak_resident_bitmap_bytes"] <= (
        training0["max_tensor_bitmap_bytes"] + WINDOW_BYTES
    )
    assert receiver["post_load"] is True
    assert receiver["direct_ops"] >= 2
    assert sender1["stats"]["delta_bytes"] + sender1["stats"]["full_bytes"] > 0
    # Only broadcast source packs into the channel; the second sender channel
    # reports zero packed bytes.
    assert sender1["channel_stats"] == {"delta": 0, "full": 0, "skip": 0}
    assert training0["channel_stats"]["delta"] == (
        (bitmap.packed_bytes(16) + 4 * 4)  # col: 2 bitmap + 4 values
        + (bitmap.packed_bytes(40) + 4 * 4)  # embed: 5 bitmap + 4 values
    )
    assert training0["channel_stats"]["full"] == 32 + 32 + 48
    assert training0["channel_stats"]["skip"] == 0
