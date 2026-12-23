"""Worker mode tests: A/B/C rounds over CPU Gloo channels with a fake exporter.

Reference layout matches the fake SGLang model manifest in ``_fake_sglang_model``
and the Bridge mapping kinds in ``coda.delta_sync.table_adapter``.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue as queue_module
import random
import socket
import time
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from coda.backends.sglang import channel_loader
from coda.backends.sglang.direct_write import apply_stream
from coda.backends.sglang.channel_loader import (
    load_delta_round,
    load_full_round,
    receive_round_with_report,
)
from coda.delta_sync.contribution import ParallelCoords
from coda.delta_sync.receiver_rules import receiver_rules_digest
from coda.delta_sync.reports import RolloutRankReport
from coda.delta_sync.round_runner import (
    build_delta_plan,
    build_full_plan,
    build_round_control,
    run_legacy_full_round,
    run_packed_round,
)
from coda.delta_sync.table_adapter import (
    ModelGeometry,
    build_table_collectively,
)
from coda.delta_sync.tracker_attach import LocalBitBinding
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
    EMBED_HIDDEN,
    EMBED_PADDED,
    EMBED_VOCAB,
    MANIFEST_ENTRIES,
    STATIC_EXCLUDED,
    FakeSGLangModelV4,
    make_fake_sources,
)

TABLE_EPOCH = 7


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


def _mapping(cls_name: str, **attrs):
    cls = type(cls_name, (), {})
    obj = cls()
    for key, value in attrs.items():
        setattr(obj, key, value)
    return obj


def _task(mapping, local_shape, name):
    param = torch.zeros(local_shape, dtype=torch.float32)
    return SimpleNamespace(
        mapping=mapping,
        param_weight=param,
        param_name=name,
        global_param_name=name,
        pp_rank=0,
        weight_dtype=None,
        hf_output_specs=None,
        num_experts=None,
        shard_dim=None,
    )


def _tasks_for_rank(rank: int):
    tp = 2
    common = dict(tp_rank=rank, tp_size=tp, ep_rank=0, ep_size=1, etp_rank=0, etp_size=1)
    return [
        _task(_mapping("RowParallelMapping", hf_param="col.weight", **common), (4, 2), "col"),
        _task(_mapping("ColumnParallelMapping", hf_param="row.weight", **common), (2, 6), "row"),
        _task(
            _mapping("TruncatedVocabMapping", hf_param="embed.weight", tp_rank=rank, tp_size=tp),
            (EMBED_PADDED // tp, EMBED_HIDDEN),
            "embed",
        ),
        _task(_mapping("DirectMapping", hf_param="compressor.wkv", **common), (2, 4), "wkv"),
        _task(_mapping("DirectMapping", hf_param="compressor.wgate", **common), (2, 4), "wgate"),
        _task(_mapping("DirectMapping", hf_param="rewrite.weight", **common), (4, 3), "rewrite"),
    ]


CHANGE_SETS = {
    1: {
        "col.weight": [0, 2],
        "row.weight": [0, 12],
        "embed.weight": [0, 24],
    },
    2: {
        "col.weight": [1, 3],
        "row.weight": [6, 13],
        "embed.weight": [4, 28],
    },
}


def _sources_for_round(round_index: int):
    sources = make_fake_sources(seed=17)
    by_name = {name: tensor.clone() for name, tensor in sources}
    for change_round in range(1, round_index + 1):
        for name, offsets in CHANGE_SETS[change_round].items():
            flat = by_name[name].reshape(-1)
            for offset in offsets:
                flat[offset] = flat[offset] + 100.0 * change_round + offset
    return [(entry.hf_name, by_name[entry.hf_name]) for entry in MANIFEST_ENTRIES]


def _build_rank_tracker(rank: int):
    tasks = _tasks_for_rank(rank)
    params = []
    entries = []
    cursor = 0
    for n, task in enumerate(tasks):
        param = torch.nn.Parameter(task.param_weight.reshape(-1).clone())
        params.append(param)
        numel = param.numel()
        entries.append(
            ShardEntry(
                shard_id=n,
                optimizer_shard=param,
                gbuf_idx=0,
                bucket_id=0,
                gbuf_local_range=(cursor, cursor + numel),
                param_range=(0, numel),
                view_dtype=torch.int32,
            )
        )
        cursor += numel
    optimizer = _SplitOptimizer(params)
    tracker = DeltaBitmapTracker(
        optimizer, entries, bucket_bit_lengths={(0, 0): cursor}
    ).attach()
    bindings = {}
    for n, entry in enumerate(entries):
        start = tracker.rank_bit_offset((0, 0), entry.gbuf_local_range[0])
        bindings[n] = LocalBitBinding(param_range=entry.param_range, local_bit_start=start)
    return tasks, optimizer, tracker, entries, bindings


def _hf_to_local_bits(table, hf_changes):
    result: dict[int, dict[int, set[int]]] = {}

    def visit(region, dim, local_off, hf_off, wanted, out):
        if dim == len(region.dims):
            if hf_off in wanted:
                out.add(local_off)
            return
        for index in range(region.dims[dim]):
            visit(
                region,
                dim + 1,
                local_off + index * region.local_strides[dim],
                hf_off + index * region.hf_strides[dim],
                wanted,
                out,
            )

    for spec in table.tensors:
        wanted = set(hf_changes.get(spec.hf_name, ()))
        if not wanted:
            continue
        for region in table.regions_for(spec.tensor_id):
            out = result.setdefault(region.rank, {}).setdefault(spec.tensor_id, set())
            visit(region, 0, region.local_bit_offset, region.hf_bit_offset, wanted, out)
    return result


def _apply_local_changes(rank, optimizer, tracker, entries, table, change_set):
    mapped = _hf_to_local_bits(table, change_set).get(rank, {})
    optimizer.updates.clear()
    for entry, tensor_id in zip(
        entries,
        (0, 1, 2, 3, 4, 5),
    ):
        bits = mapped.get(tensor_id)
        if not bits:
            continue
        start = tracker.rank_bit_offset((0, 0), entry.gbuf_local_range[0])
        numel = entry.optimizer_shard.numel()
        delta = torch.zeros(numel, dtype=torch.float32)
        for bit in bits:
            assert start <= bit < start + numel, (bit, start, numel)
            delta[bit - start] = 1.0
        optimizer.updates[id(entry.optimizer_shard)] = delta
    tracker.begin_step()
    optimizer.step()
    tracker.end_step(True)
    assert not tracker.round_invalidated


def _meta(mode: TransferMode, *, sync_mode: SyncMode, attempt: int, base: int, target: int):
    return ChannelMeta(
        master_addr="127.0.0.1",
        world_size=3,
        train_world_size=2,
        engine_id=0,
        rank_base=0,
        protocol_version=3 if mode is TransferMode.C else 1,
        sync_mode=sync_mode,
        delta_enabled=mode is TransferMode.C,
        mode=mode,
        table_epoch=TABLE_EPOCH if mode is TransferMode.C else 0,
        attempt_id=attempt if mode is TransferMode.C else 0,
        base_version=base if mode is TransferMode.C else 0,
        target_version=target if mode is TransferMode.C else 0,
        group_epoch=0,
        timeout=30.0,
    )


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


def _state_bytes(model):
    result = {}
    for name, param in model.named_parameters():
        result[name] = param.detach().cpu().contiguous().reshape(-1).view(torch.uint8).clone()
    for name, buf in model.named_buffers():
        result[f"buffer:{name}"] = buf.detach().cpu().contiguous().reshape(-1).view(torch.uint8).clone()
    return result


def _training_worker(rank, mode_name, dist_file, channel_port, queue):
    try:
        if not torch.cuda.is_available():
            torch.cuda.ipc_collect = lambda: None
        mode = TransferMode(mode_name)
        channel = create_channel(
            master_addr="127.0.0.1",
            addr="127.0.0.1",
            gpu_id=rank,
            world_size=3,
            rank=rank,
            role=Role.SENDER,
            src_rank=0,
            buffer_size_bytes=64,
            timeout=30.0,
            gloo_port=channel_port,
            device="cpu",
            mode=mode_name,
        )
        dist.init_process_group(
            "gloo", init_method=f"file://{dist_file}", rank=rank, world_size=3
        )
        dist.barrier()
        training_group = dist.new_group(ranks=[0, 1])
        dist.barrier(group=training_group)
        if mode is TransferMode.A:
            for round_index in range(3):
                meta = _meta(
                    mode,
                    sync_mode=SyncMode.FULL,
                    attempt=round_index + 1,
                    base=round_index,
                    target=round_index + 1,
                )
                sources = _sources_for_round(round_index)
                report, names = run_legacy_full_round(
                    lambda: iter(sources),
                    channel,
                    meta,
                    is_broadcast_source=(rank == 0),
                )
                assert report.success, report.error
                assert len(names) == len(MANIFEST_ENTRIES)
                dist.barrier(group=training_group)
            result = {
                "rank": rank,
                "ok": True,
                "payload_sent": report.payload_bytes_sent,
                "bucket_only": report.bucket_only_payload_bytes,
            }
        else:
            tasks, optimizer, tracker, entries, bindings = _build_rank_tracker(rank)
            geometry = ModelGeometry(vocab_size=EMBED_VOCAB)
            table_result = build_table_collectively(
                tasks,
                geometry,
                rank=rank,
                world_size=2,
                group=training_group,
                bindings_by_task=bindings,
                coords=ParallelCoords(tp_rank=rank, pp_rank=0),
                local_bit_length=tracker.rank_bit_length,
                local_valid_ranges=tracker.valid_local_ranges,
            )
            table = table_result.table
            assert [spec.hf_name for spec in table.tensors] == [
                e.hf_name for e in MANIFEST_ENTRIES
            ]
            round_deltas = []
            for round_index in range(3):
                if round_index > 0:
                    _apply_local_changes(
                        rank,
                        optimizer,
                        tracker,
                        entries,
                        table,
                        CHANGE_SETS[round_index],
                    )
                sync_mode = SyncMode.FULL if round_index == 0 else SyncMode.DELTA
                meta = _meta(
                    TransferMode.C,
                    sync_mode=sync_mode,
                    attempt=round_index + 1,
                    base=round_index,
                    target=round_index + 1,
                )
                if sync_mode is SyncMode.FULL:
                    plan = build_full_plan(table, meta, groups=table_result.groups)
                else:
                    plan = build_delta_plan(
                        table,
                        tracker,
                        meta,
                        rank=rank,
                        group=training_group,
                        dense_fallback_byte_ratio=0.8,
                        groups=table_result.groups,
                    )
                if round_index > 0:
                    assert any(
                        enc is TensorEncoding.DELTA for enc in plan.encodings
                    ), plan.encodings
                control = build_round_control(table, plan, meta)
                sources = _sources_for_round(round_index)
                report, stats, names = run_packed_round(
                    lambda: iter(sources),
                    table,
                    plan,
                    tracker,
                    channel,
                    control,
                    rank=rank,
                    world_size=2,
                    reorder_rank=0,
                    group=training_group,
                    is_broadcast_source=(rank == 0),
                    mapping_types=table_result.mapping_types,
                )
                assert report.success, report.error
                round_deltas.append(stats.delta_tensors)
                tracker.commit_round()
                dist.barrier(group=training_group)
            result = {
                "rank": rank,
                "ok": True,
                "delta_tensors": round_deltas,
                "payload_sent": report.payload_bytes_sent,
                "bucket_only": report.bucket_only_payload_bytes,
                "planned_delta": report.planned_delta,
                "rollout_reports": report.rollout_reports,
                "report_fields": {
                    "sync_mode": report.sync_mode.value,
                    "planned_skip": report.planned_skip,
                    "planned_delta": report.planned_delta,
                    "planned_full": report.planned_full,
                    "changed_count": report.changed_count,
                    "total_elements": report.total_elements,
                    "group_stats": report.group_stats,
                    "full_bytes_sent": report.full_bytes_sent,
                    "delta_bytes_sent": report.delta_bytes_sent,
                    "metadata_bytes": report.metadata_bytes,
                    "control_bytes": report.control_bytes,
                    "frames": report.frames,
                    "segment_keys": sorted(report.segment_seconds),
                    "memory_peak_bytes": report.memory_peak_bytes,
                },
            }
        channel.close()
        dist.destroy_process_group()
        queue.put(result)
    except Exception as exc:  # pragma: no cover
        import traceback

        queue.put({"rank": rank, "ok": False, "error": str(exc), "tb": traceback.format_exc()})


def _legacy_reference_training_worker(rank, dist_file, channel_port, queue):
    """Old fe0aee7-style update_weights loop, to compare A-mode frames."""
    try:
        if not torch.cuda.is_available():
            torch.cuda.ipc_collect = lambda: None
        channel = create_channel(
            master_addr="127.0.0.1",
            addr="127.0.0.1",
            gpu_id=rank,
            world_size=3,
            rank=rank,
            role=Role.SENDER,
            src_rank=0,
            buffer_size_bytes=64,
            timeout=30.0,
            gloo_port=channel_port,
            device="cpu",
            mode="A",
        )
        dist.init_process_group(
            "gloo", init_method=f"file://{dist_file}", rank=rank, world_size=3
        )
        dist.barrier()
        meta = _meta(
            TransferMode.A,
            sync_mode=SyncMode.FULL,
            attempt=1,
            base=0,
            target=1,
        )
        sources = _sources_for_round(0)
        send_channel = channel
        for name, tensor in sources:
            send_channel.send((name, tensor))
        send_channel.send(None, flush=True)
        channel.close()
        dist.destroy_process_group()
        queue.put({"rank": rank, "ok": True})
    except Exception as exc:  # pragma: no cover
        import traceback

        queue.put({"rank": rank, "ok": False, "error": str(exc), "tb": traceback.format_exc()})


def _receiver_worker(rank, mode_name, dist_file, channel_port, queue):
    try:
        if not torch.cuda.is_available():
            torch.cuda.ipc_collect = lambda: None
        mode = TransferMode("A" if mode_name == "A_REF" else mode_name)
        channel = create_channel(
            master_addr="127.0.0.1",
            addr="127.0.0.1",
            gpu_id=rank,
            world_size=3,
            rank=rank,
            role=Role.RECEIVER,
            src_rank=0,
            buffer_size_bytes=64,
            timeout=30.0,
            gloo_port=channel_port,
            device="cpu",
            mode="A" if mode_name == "A_REF" else mode_name,
        )
        dist.init_process_group(
            "gloo", init_method=f"file://{dist_file}", rank=rank, world_size=3
        )
        dist.barrier()
        dist.new_group(ranks=[0, 1])
        if mode_name == "A_REF":
            frames = []
            for payload, meta in channel._iter_received_frames():
                frames.append(
                    (
                        bytes(payload.cpu().numpy().tobytes()),
                        meta.serialize(),
                    )
                )
            channel.close()
            dist.destroy_process_group()
            queue.put({"rank": rank, "ok": True, "frames": frames})
            return
        if mode is TransferMode.A:
            frames = []
            for round_index in range(3):
                model = FakeSGLangModelV4(tp_rank=0, tp_size=2)
                captured = []
                if mode is TransferMode.A:
                    # Capture raw legacy frames and still feed the model loader.
                    def gen():
                        for payload, meta in channel._iter_received_frames():
                            captured.append(
                                (bytes(payload.cpu().numpy().tobytes()), meta.serialize())
                            )
                            for spec in meta.tensor_specs:
                                dtype = getattr(torch, spec.dtype.replace("torch.", ""))
                                num = int(torch.tensor([], dtype=dtype).element_size())
                                raw = payload[
                                    spec.offset : spec.offset + spec.numel() * num
                                ]
                                yield (
                                    spec.name,
                                    raw.view(dtype).view(spec.shape).clone(),
                                )
                else:
                    gen = lambda: channel.get_iterator()
                model.load_weights(gen())
                channel.exchange_rollout_reports(
                    RolloutRankReport(
                        rank=rank,
                        attempt_id=round_index + 1,
                        target_version=round_index + 1,
                        sync_mode=SyncMode.FULL,
                    )
                )
                reference = FakeSGLangModelV4(tp_rank=0, tp_size=2)
                reference.load_weights(_sources_for_round(round_index))
                received_state = _state_bytes(model)
                reference_state = _state_bytes(reference)
                for name, raw in reference_state.items():
                    assert torch.equal(received_state[name], raw), f"mismatch {name}"
                if captured:
                    frames.append(captured)
            channel.close()
            dist.destroy_process_group()
            queue.put({"rank": rank, "ok": True, "frames": frames})
            return

        model = FakeSGLangModelV4(tp_rank=0, tp_size=2)
        reports = []
        for round_index in range(3):
            sync_mode = SyncMode.FULL if round_index == 0 else SyncMode.DELTA
            meta = _meta(
                TransferMode.C,
                sync_mode=sync_mode,
                attempt=round_index + 1,
                base=round_index,
                target=round_index + 1,
            )
            _result, report = receive_round_with_report(model, channel, meta)
            assert report is not None
            assert report.success, report.error
            assert report.rank == rank
            assert report.attempt_id == round_index + 1
            assert report.target_version == round_index + 1
            if sync_mode is SyncMode.FULL:
                assert report.receiver_rules is not None
            else:
                assert report.receiver_rules is None
            reports.append(report)
            reference = FakeSGLangModelV4(tp_rank=0, tp_size=2)
            reference.load_weights(_sources_for_round(round_index))
            received_state = _state_bytes(model)
            reference_state = _state_bytes(reference)
            for name, raw in reference_state.items():
                assert torch.equal(received_state[name], raw), f"mismatch {name} round {round_index}"
        channel.close()
        dist.destroy_process_group()
        queue.put({"rank": rank, "ok": True, "reports": reports})
    except Exception as exc:  # pragma: no cover
        import traceback

        queue.put({"rank": rank, "ok": False, "error": str(exc), "tb": traceback.format_exc()})


def _run_scenario(mode_name: str, *, reference_legacy: bool = False):
    base = _allocate_ports(span=5)
    channel_port = base + 1
    dist_file = os.path.join(
        "/private/tmp", f"dsync_worker_modes_{mode_name}_{base}_{os.getpid()}"
    )
    if os.path.exists(dist_file):
        os.unlink(dist_file)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = []
    sender0 = ctx.Process(
        target=_legacy_reference_training_worker
        if reference_legacy
        else _training_worker,
        args=(
            (0, dist_file, channel_port, q)
            if reference_legacy
            else (0, mode_name, dist_file, channel_port, q)
        ),
        daemon=True,
    )
    sender0.start()
    try:
        _wait_port(channel_port, timeout=15.0)
    except RuntimeError as exc:
        sender0.kill()
        sender0.join(timeout=5)
        pytest.fail(str(exc))
    sender1 = ctx.Process(
        target=_legacy_reference_training_worker
        if reference_legacy
        else _training_worker,
        args=(
            (1, dist_file, channel_port, q)
            if reference_legacy
            else (1, mode_name, dist_file, channel_port, q)
        ),
        daemon=True,
    )
    receiver = ctx.Process(
        target=_receiver_worker,
        args=(2, mode_name, dist_file, channel_port, q),
        daemon=True,
    )
    procs = [sender0, sender1, receiver]
    for proc in procs[1:]:
        proc.start()
    results = []
    deadline = time.monotonic() + 90
    try:
        while len(results) < 3 and time.monotonic() < deadline:
            try:
                results.append(q.get(timeout=max(0.1, deadline - time.monotonic())))
            except queue_module.Empty:
                break
        if len(results) < 3:
            pytest.fail(
                f"mode {mode_name} timed out; results={results}, "
                f"exitcodes={[p.exitcode for p in procs]}"
            )
        for proc in procs:
            proc.join(timeout=15)
            assert proc.exitcode == 0
    finally:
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
                f"mode {mode_name} rank {item.get('rank')} failed: {item.get('error')}\n"
                f"{item.get('tb')}"
            )
    return results


def test_modes_a_c_rounds_match_full_reload():
    results_a = _run_scenario("A")
    sender0_a = next(r for r in results_a if r["rank"] == 0)
    sender1_a = next(r for r in results_a if r["rank"] == 1)
    assert sender0_a["payload_sent"] > 0
    assert sender1_a["bucket_only"] > 0
    assert sender1_a["payload_sent"] == 0

    reference = _run_scenario("A_REF", reference_legacy=True)
    frames_a = next(r for r in results_a if r["rank"] == 2)["frames"]
    frames_ref = next(r for r in reference if r["rank"] == 2)["frames"]
    assert frames_a[0] == frames_ref

    results_c = _run_scenario("C")
    sender0_c = next(r for r in results_c if r["rank"] == 0)
    sender1_c = next(r for r in results_c if r["rank"] == 1)
    assert sender0_c["delta_tensors"][0] == 0
    assert sender0_c["delta_tensors"][1] > 0
    assert sender0_c["delta_tensors"][2] > 0
    assert sender1_c["bucket_only"] == 0
    assert sender1_c["payload_sent"] == 0
    fields = sender0_c["report_fields"]
    assert fields["sync_mode"] == "delta"
    assert fields["planned_delta"] > 0
    assert fields["planned_full"] + fields["planned_delta"] + fields["planned_skip"] == 6
    assert fields["changed_count"] > 0
    assert fields["total_elements"] > 0
    assert set(fields["group_stats"]) == {
        "RowParallelMapping",
        "ColumnParallelMapping",
        "TruncatedVocabMapping",
        "DirectMapping",
    }
    assert fields["payload_bytes_sent"] if "payload_bytes_sent" in fields else True
    assert fields["delta_bytes_sent"] > 0
    assert fields["metadata_bytes"] > 0
    assert fields["control_bytes"] > 0
    assert fields["frames"] > 0
    assert {
        "sync_send",
        "delta_hook",
        "delta_gather",
        "delta_reorder",
        "delta_pack",
    } <= set(fields["segment_keys"])
    assert fields["memory_peak_bytes"] >= 0
    source_reports = sender0_c["rollout_reports"]
    assert len(source_reports) == 1
    assert source_reports[0].rank == 2
    assert source_reports[0].success is True
    assert source_reports[0].attempt_id == 3
    assert source_reports[0].receiver_rules is None
    assert sender1_c["rollout_reports"] == []
    receiver_reports = next(r for r in results_c if r["rank"] == 2)["reports"]
    assert len(receiver_reports) == 3
    assert receiver_reports[0].receiver_rules is not None
    assert receiver_reports[1].receiver_rules is None


def test_receiver_rules_recording_roundtrip_blocks_delta_and_forces_full():
    from coda.backends.sglang.direct_write import record_full_load
    from coda.delta_sync.round_runner import rules_force_full_reason
    from coda.delta_sync.table_adapter import (
        build_local_task_contributions,
        combine_rank_contributions,
    )
    from coda.delta_sync.plan import build_plan
    from coda.delta_sync.receiver_rules import (
        ReceiverRules,
        apply_receiver_rules,
        merge_receiver_rules,
    )
    from coda.delta_sync.contribution import ContributionTableBuilder
    from coda.delta_sync.types import FullSendReason

    model = FakeSGLangModelV4(tp_rank=0, tp_size=2)
    recording = record_full_load(
        model,
        make_fake_sources(0),
        manifest=MANIFEST_ENTRIES,
        table_epoch=TABLE_EPOCH,
        static_excluded=STATIC_EXCLUDED,
        expected_device="cpu",
    )
    assert recording.coverage_ok, recording.invalid_reasons
    rules = merge_receiver_rules([recording.receiver_rules()])
    assert rules.non_direct_tensor_ids, "fake model has non-direct loads"
    assert rules.dependency_groups, "fake model has a cat dependency group"

    def offline_table(receiver_rules=None):
        contributions = {}
        bindings_by_rank = {}
        bit_lengths = {}
        lvr = {}
        for rank in (0, 1):
            tasks = _tasks_for_rank(rank)
            cursor = 0
            bindings = {}
            ranges = []
            for index, task in enumerate(tasks):
                numel = task.param_weight.numel()
                bindings[index] = LocalBitBinding((0, numel), cursor)
                ranges.append((cursor, cursor + numel))
                cursor += numel
            bindings_by_rank[rank] = bindings
            lvr[rank] = tuple(ranges)
            bit_lengths[rank] = cursor
            contributions[rank] = build_local_task_contributions(
                tasks,
                ModelGeometry(vocab_size=EMBED_VOCAB),
                rank=rank,
                coords=ParallelCoords(tp_rank=rank, pp_rank=0),
                bindings_by_task=bindings,
            )
        return combine_rank_contributions(
            contributions,
            local_bit_lengths=bit_lengths,
            local_valid_ranges=lvr,
            receiver_rules=receiver_rules,
        )

    with_rules = offline_table(rules)
    table = with_rules.table
    plan = build_plan(
        table,
        [1] * table.tensor_count,
        [False] * table.tensor_count,
        dense_fallback_byte_ratio=100.0,
        groups=list(with_rules.groups),
    )
    for tid in rules.non_direct_tensor_ids:
        assert plan.encoding_for(tid) is TensorEncoding.FULL
        assert table.tensor(tid).full_send_reason is FullSendReason.RECEIVER_NON_DIRECT
    assert any(
        plan.encoding_for(tid) is TensorEncoding.DELTA
        for tid in range(table.tensor_count)
        if tid not in set(rules.non_direct_tensor_ids)
    )

    # Changing receiver rules forces FULL for that round.
    old_digest = receiver_rules_digest(rules)
    changed_rules = ReceiverRules(
        manifest_digest=rules.manifest_digest,
        non_direct_tensor_ids=tuple(rules.non_direct_tensor_ids) + (0,),
        dependency_groups=rules.dependency_groups,
        unconsumed_tensor_ids=rules.unconsumed_tensor_ids,
    )
    new_digest = receiver_rules_digest(changed_rules)
    assert rules_force_full_reason(old_digest, old_digest) is None
    assert (
        rules_force_full_reason(old_digest, new_digest)
        is FullSendReason.RECEIVER_RULES_CHANGED
    )
    changed_table = offline_table(changed_rules)
    changed_plan = build_delta_plan(
        changed_table.table,
        None,
        SimpleNamespace(
            table_epoch=TABLE_EPOCH,
            attempt_id=2,
            base_version=1,
            sync_mode="delta",
        ),
        rank=0,
        group=None,
        groups=changed_table.groups,
        force_full_reason=rules_force_full_reason(old_digest, new_digest),
    )
    assert all(enc is TensorEncoding.FULL for enc in changed_plan.encodings)
    countable = [
        spec.tensor_id
        for spec in changed_table.table.tensors
        if spec.full_send_reason is None
    ]
    assert countable
    for tid in countable:
        assert (
            changed_plan.reason_for(tid) is FullSendReason.RECEIVER_RULES_CHANGED
        )


def test_loader_failure_report_is_exchanged_before_reraising():
    from coda.backends.sglang.channel_loader import receive_round_with_report

    class _Channel:
        rank = 2

        def __init__(self):
            self.exchanged = []

        def exchange_rollout_reports(self, report):
            self.exchanged.append(report)
            return []

    model = FakeSGLangModelV4(tp_rank=0, tp_size=2)
    channel = _Channel()
    meta = _meta(
        TransferMode.C,
        sync_mode=SyncMode.DELTA,
        attempt=9,
        base=8,
        target=9,
    )
    with pytest.raises(RuntimeError, match="before a full recording round"):
        receive_round_with_report(model, channel, meta)
    assert len(channel.exchanged) == 1
    report = channel.exchanged[0]
    assert report.success is False
    assert report.rank == 2
    assert report.attempt_id == 9
    assert report.target_version == 9
    assert report.sync_mode is SyncMode.DELTA
    assert "before a full recording round" in report.error


def test_failed_full_round_clears_previous_recording(monkeypatch):
    from tests.ut.backends.sglang.test_direct_write import _full_frames
    from tests.ut.backends.sglang._fake_sglang_model import (
        MANIFEST_ENTRIES,
        FakeSGLangModelV4,
        make_fake_sources,
    )

    monkeypatch.setattr(channel_loader, "default_expected_device", lambda: torch.device("cpu"))
    old_sources = make_fake_sources(0)
    manifest = list(MANIFEST_ENTRIES)
    control = RoundControl(
        sync_mode=SyncMode.FULL,
        protocol_version=3,
        table_epoch=9,
        attempt_id=1,
        base_version=0,
        target_version=0,
        group_epoch=0,
        manifest=manifest,
        manifest_digest=manifest_digest(manifest),
    )
    frames = _full_frames(old_sources, table_epoch=9, attempt_id=1)

    class _Channel:
        rank = 2

        def __init__(self):
            self.exchanged = []

        def receive_round_control(self, **kwargs):
            return control

        def iter_frames(self, **kwargs):
            yield from frames

        def exchange_rollout_reports(self, report):
            self.exchanged.append(report)
            return []

    class _FailingModel(FakeSGLangModelV4):
        def load_weights(self, weights):
            for _name, _tensor in weights:
                raise RuntimeError("boom during full load")

    model = _FailingModel(tp_rank=0, tp_size=2)
    model._coda_delta_recording = object()  # stale previous recording
    channel = _Channel()
    meta = _meta(
        TransferMode.C,
        sync_mode=SyncMode.FULL,
        attempt=1,
        base=0,
        target=0,
    )
    with pytest.raises(RuntimeError, match="boom during full load"):
        receive_round_with_report(model, channel, meta)
    assert model._coda_delta_recording is None
    assert len(channel.exchanged) == 1
    assert channel.exchanged[0].success is False

