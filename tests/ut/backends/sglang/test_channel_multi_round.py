"""Three consecutive rounds (FULL -> DELTA -> all-SKIP DELTA) over one channel."""

from __future__ import annotations

import multiprocessing as mp
import os
import queue as queue_module
import random
import socket
import time

import pytest
import torch
import torch.distributed as dist

from coda.backends.sglang import channel_loader
from coda.backends.sglang.direct_write import record_full_load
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
from coda.delta_sync.types import TensorEncoding
from coda.transfer_mesh import (
    ChannelMeta,
    Role,
    RoundControl,
    SyncMode,
    TransferMode,
    create_channel,
    manifest_digest,
)
from tests.ut.backends.sglang._fake_sglang_model import (
    MANIFEST_ENTRIES,
    STATIC_EXCLUDED,
    FakeSGLangModelV4,
    clone_sources,
    make_fake_sources,
    sources_to_dict,
)

TABLE_EPOCH = 23
LOCAL_CHANGES = {
    0: {0: [0, 5], 2: [0, 7], 3: [0]},
    1: {0: [1, 6], 2: [3, 19]},
}


class _SplitOptimizer(torch.optim.Optimizer):
    def __init__(self, params):
        super().__init__(params, {"lr": 0.0})
        self.updates = {}

    def step(self, closure=None):
        with torch.no_grad():
            for group in self.param_groups:
                for param in group["params"]:
                    delta = self.updates.pop(id(param), None)
                    if delta is not None:
                        param.add_(delta)
        return None


def _allocate_ports(span: int = 5):
    rng = random.Random((time.time_ns() ^ (id(object()) & 0xFFFFFFFF)) & 0xFFFFFFFF)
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


def _build_round_table(rank: int):
    cursors = [0, 0]
    params = []
    entries = []
    local_ranges = {0: [], 1: []}
    for entry in MANIFEST_ENTRIES:
        numel = entry.shape[0] * entry.shape[1]
        local_numel = numel // 2
        offsets = {}
        for r in (0, 1):
            start = cursors[r]
            offsets[r] = start
            cursors[r] += local_numel
            local_ranges[r].append((start, start + local_numel))
        if rank in (0, 1):
            param = torch.nn.Parameter(torch.zeros(local_numel, dtype=torch.float32))
            params.append(param)
            entries.append(
                ShardEntry(
                    shard_id=entry.tensor_id,
                    optimizer_shard=param,
                    gbuf_idx=0,
                    bucket_id=0,
                    gbuf_local_range=(offsets[rank], offsets[rank] + local_numel),
                    param_range=(0, local_numel),
                    view_dtype=torch.int32,
                )
            )
    builder = ContributionTableBuilder()
    for entry in MANIFEST_ENTRIES:
        group_ids = ("compressor",) if entry.hf_name.startswith("compressor.") else ()
        tid = builder.add_tensor(
            entry.hf_name, entry.shape, torch.float32, group_ids=group_ids
        )
        assert tid == entry.tensor_id
        for r in (0, 1):
            start, end = local_ranges[r][tid]
            builder.add_regions(
                tid,
                sharded_regions(
                    rank=r,
                    local_bit_offset=start,
                    hf_shape=entry.shape,
                    shard_dim=0,
                    tp_rank=r,
                    tp_size=2,
                ),
            )
    optimizer = _SplitOptimizer(params)
    tracker = DeltaBitmapTracker(
        optimizer, entries, bucket_bit_lengths={(0, 0): cursors[rank]}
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
        local_valid_ranges={r: tuple(tracker.shard_local_ranges.values()) for r in (0, 1)},
    )
    return table, tracker


def _make_v0_v1():
    v0 = make_fake_sources(seed=29)
    v1 = clone_sources(v0)
    v1_map = sources_to_dict(v1)
    for tid, entry in enumerate(MANIFEST_ENTRIES):
        flat = v1_map[entry.hf_name].reshape(-1)
        local_numel = entry.shape[0] * entry.shape[1] // 2
        for rank, per_tensor in LOCAL_CHANGES.items():
            for bit in per_tensor.get(tid, []):
                offset = rank * local_numel + bit
                flat[offset] = flat[offset] + 100.0 + offset
    return v0, v1


def _state_bytes(model):
    result = {}
    for name, param in model.named_parameters():
        result[name] = param.detach().cpu().contiguous().reshape(-1).view(torch.uint8).clone()
    for name, buf in model.named_buffers():
        result[f"buffer:{name}"] = buf.detach().cpu().contiguous().reshape(-1).view(torch.uint8).clone()
    return result


def _round_control(sync_mode, manifest, plan=None, *, table_epoch, attempt_id, base_version, target_version):
    entries = list(manifest)
    return RoundControl(
        sync_mode=sync_mode,
        protocol_version=2,
        delta_enabled=True,
        table_epoch=table_epoch,
        attempt_id=attempt_id,
        base_version=base_version,
        target_version=target_version,
        group_epoch=0,
        manifest=entries,
        manifest_digest=manifest_digest(entries),
        plan=plan.encodings_bytes() if plan is not None and sync_mode is SyncMode.DELTA else b"",
        tensor_count=len(entries),
    )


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
            mode=TransferMode.C,
        )
        dist.init_process_group(
            "gloo", init_method=f"file://{dist_file}", rank=rank, world_size=3
        )
        dist.barrier()
        training_group = dist.new_group(ranks=[0, 1])
        dist.barrier(group=training_group)
        table, tracker = _build_round_table(rank)
        decision = all_reduce_decision_inputs(
            table,
            count_local_changes(table, rank, tracker.rank_bitmap),
            torch.zeros(len(MANIFEST_ENTRIES), dtype=torch.bool),
            False,
            group=training_group,
        )
        plan_delta = build_plan(
            table,
            decision.changed_counts,
            decision.full_flags,
            round_invalidated=decision.round_invalidated,
            groups=groups_from_table(table),
            table_epoch=TABLE_EPOCH,
            attempt_id=2,
            base_version=0,
        )
        plan_full = build_plan(
            table,
            [0] * len(MANIFEST_ENTRIES),
            round_invalidated=True,
            groups=groups_from_table(table),
            table_epoch=TABLE_EPOCH,
            attempt_id=1,
            base_version=0,
        )
        plan_skip = build_plan(
            table,
            [0] * len(MANIFEST_ENTRIES),
            groups=groups_from_table(table),
            table_epoch=TABLE_EPOCH,
            attempt_id=3,
            base_version=1,
        )
        assert all(enc is TensorEncoding.FULL for enc in plan_full.encodings)
        assert all(enc is TensorEncoding.SKIP for enc in plan_skip.encodings)
        v0, v1 = _make_v0_v1()

        rounds = [
            (plan_full, _round_control(SyncMode.FULL, MANIFEST_ENTRIES, None, table_epoch=TABLE_EPOCH, attempt_id=1, base_version=0, target_version=0), v0),
            (plan_delta, _round_control(SyncMode.DELTA, MANIFEST_ENTRIES, plan_delta, table_epoch=TABLE_EPOCH, attempt_id=2, base_version=0, target_version=1), v1),
            (plan_skip, _round_control(SyncMode.DELTA, MANIFEST_ENTRIES, plan_skip, table_epoch=TABLE_EPOCH, attempt_id=3, base_version=1, target_version=2), v1),
        ]
        active_after = []
        for plan, control, sources in rounds:
            source = StreamingBitmapSource(
                table,
                plan,
                tracker.rank_bitmap,
                rank=rank,
                world_size=2,
                reorder_rank=0,
                group=training_group,
                window_bytes=1,
                tile_bits=8,
            )
            packer = StreamingWeightPacker(
                table,
                plan,
                source,
                channel,
                broadcast_source=(rank == 0),
                control=control,
            )
            exported = [(entry.hf_name, sources_to_dict(sources)[entry.hf_name]) for entry in MANIFEST_ENTRIES]
            packer.run(exported)
            active_after.append(bool(getattr(channel, "_round_active", None)))
        assert done_event.wait(timeout=30)
        dist.barrier()
        stats = channel.get_byte_stats()
        result = {
            "rank": rank,
            "ok": True,
            "active_after": active_after,
            "stats": {
                "delta": stats.delta_bytes,
                "full": stats.full_bytes,
                "skip": stats.skip_bytes,
                "metadata": stats.metadata_bytes,
                "control": stats.control_bytes,
                "frames": stats.frames,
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
            mode=TransferMode.C,
        )
        dist.init_process_group(
            "gloo", init_method=f"file://{dist_file}", rank=rank, world_size=3
        )
        dist.barrier()
        dist.new_group(ranks=[0, 1])
        end_counts = []
        original_iter = channel.iter_frames

        def counting_iter(*args, **kwargs):
            for payload, meta in original_iter(*args, **kwargs):
                if meta.is_end:
                    end_counts[-1] += 1
                yield payload, meta

        channel.iter_frames = counting_iter
        v0, v1 = _make_v0_v1()
        model = FakeSGLangModelV4(tp_rank=0, tp_size=2)
        model._coda_static_excluded = STATIC_EXCLUDED
        full_meta = ChannelMeta(
            master_addr="127.0.0.1",
            world_size=3,
            train_world_size=2,
            protocol_version=2,
            delta_enabled=True,
            mode=TransferMode.C,
            table_epoch=TABLE_EPOCH,
            attempt_id=1,
            base_version=0,
            target_version=0,
            group_epoch=0,
            sync_mode=SyncMode.FULL,
        )
        end_counts.append(0)
        channel_loader.load_full_round(model, channel, full_meta)
        assert end_counts[-1] == 1
        assert model.post_load_calls == 1
        recording = getattr(model, "_coda_delta_recording", None)
        assert recording is not None and recording.coverage_ok
        for attempt_id, base, target, source_version in (
            (2, 0, 1, v1),
            (3, 1, 2, v1),
        ):
            meta = ChannelMeta(
                master_addr="127.0.0.1",
                world_size=3,
                train_world_size=2,
                protocol_version=2,
                delta_enabled=True,
                mode=TransferMode.C,
                table_epoch=TABLE_EPOCH,
                attempt_id=attempt_id,
                base_version=base,
                target_version=target,
                group_epoch=0,
                sync_mode=SyncMode.DELTA,
            )
            before_post = model.post_load_calls
            end_counts.append(0)
            result = channel_loader.load_delta_round(model, channel, meta)
            assert end_counts[-1] == 1
            assert model.post_load_calls == before_post + 1
            reference = FakeSGLangModelV4(tp_rank=0, tp_size=2)
            reference.load_weights(source_version)
            received = _state_bytes(model)
            expected = _state_bytes(reference)
            for name, raw in expected.items():
                assert torch.equal(received[name], raw), f"mismatch in {name}"
            assert recording.target_version == target
        assert model.post_load_calls == 3
        assert end_counts == [1, 1, 1]
        done_event.set()
        dist.barrier()
        queue.put(
            {
                "rank": rank,
                "ok": True,
                "end_counts": end_counts,
                "post_load_calls": model.post_load_calls,
            }
        )
        channel.close()
        dist.destroy_process_group()
    except Exception as exc:  # pragma: no cover
        import traceback

        done_event.set()
        queue.put(
            {
                "rank": rank,
                "ok": False,
                "error": str(exc),
                "tb": traceback.format_exc(),
            }
        )


def test_full_delta_skip_rounds_over_same_channel_two_senders_one_receiver():
    base = _allocate_ports(span=5)
    channel_port = base + 1
    dist_file = os.path.join(
        "/private/tmp", f"dsync_multi_round_{base}_{os.getpid()}"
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
                f"multi-round test timed out; results={results}, "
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
                f"rank {item.get('rank')} failed: {item.get('error')}\n"
                f"{item.get('tb', '')}"
            )
    sender0_result = next(r for r in results if r["rank"] == 0)
    sender1_result = next(r for r in results if r["rank"] == 1)
    receiver_result = next(r for r in results if r["rank"] == 2)
    assert receiver_result["end_counts"] == [1, 1, 1]
    assert receiver_result["post_load_calls"] == 3
    assert sender0_result["active_after"] == [False, False, False]
    assert sender1_result["active_after"] == [False, False, False]
    # Non-source sender does not emit frames or payload bytes in any round.
    assert sender1_result["stats"] == {
        "delta": 0,
        "full": 0,
        "skip": 0,
        "metadata": 0,
        "control": 0,
        "frames": 0,
    }
    assert sender0_result["stats"]["full"] > 0
    assert sender0_result["stats"]["delta"] > 0
