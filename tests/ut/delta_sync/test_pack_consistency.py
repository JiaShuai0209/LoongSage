"""Collective round-decision consistency tests for StreamingWeightPacker."""

from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import replace
import queue as queue_module
import time

import pytest
import torch
import torch.distributed as dist

from coda.delta_sync import bitmap
from coda.delta_sync.contribution import ContributionTableBuilder, direct_regions
from coda.delta_sync.pack import (
    StreamingBitmapSource,
    StreamingWeightPacker,
)
from coda.delta_sync.plan import build_plan
from coda.transfer_mesh.protocol import (
    ManifestEntry,
    ProtocolError,
    RoundControl,
    SyncMode,
    manifest_digest,
)


class _Sender:
    def __init__(self):
        self.calls = 0

    def broadcast_round_control(self, control):
        self.calls += 1

    def send_full(self, **kwargs):
        self.calls += 1

    def send_delta(self, **kwargs):
        self.calls += 1

    def send_end(self):
        self.calls += 1

    def send_abort(self, reason=""):
        self.calls += 1


def _worker(rank: int, dist_file: str, scenario: str, result_queue):
    try:
        dist.init_process_group(
            "gloo",
            init_method=f"file://{dist_file}",
            rank=rank,
            world_size=2,
        )
        group = dist.new_group(ranks=[0, 1])
        dist.barrier(group=group)
        builder = ContributionTableBuilder()
        tid = builder.add_tensor("w", (4,), torch.float32)
        owner_rank = rank if scenario == "geometry" else 0
        builder.add_regions(tid, direct_regions(owner_rank, 0, (4,)))
        table = builder.build(local_bit_lengths={0: 4, 1: 4})
        counts = [1]
        if scenario == "encoding" and rank == 1:
            counts = [0]
        plan = build_plan(
            table, counts, dense_fallback_byte_ratio=10.0
        )
        window_bytes = 2 if (scenario == "window" and rank == 1) else 1
        source_plan = plan
        if scenario == "source_plan" and rank == 1:
            source_plan = build_plan(
                table, [0], dense_fallback_byte_ratio=10.0
            )
        local_bitmap = bitmap.pack_bools(torch.zeros(4, dtype=torch.bool))
        source = StreamingBitmapSource(
            table,
            source_plan,
            local_bitmap,
            rank=rank,
            world_size=2,
            reorder_rank=0,
            group=group,
            window_bytes=window_bytes,
            tile_bits=8,
        )
        control = None
        if scenario == "control" and rank == 0:
            control = RoundControl(
                sync_mode=SyncMode.DELTA,
                protocol_version=2,
                delta_enabled=True,
                table_epoch=plan.table_epoch,
                attempt_id=plan.attempt_id,
                base_version=plan.base_version,
                target_version=1,
                group_epoch=0,
                manifest=[],
                manifest_digest="digest",
                plan=plan.encodings_bytes(),
                tensor_count=1,
            )
        if scenario == "bad_manifest" and rank == 1:
            bad_entries = [
                ManifestEntry(0, "w", (4,), "torch.float32"),
                ManifestEntry(2, "w", (4,), "torch.float32"),
            ]
            control = RoundControl(
                sync_mode=SyncMode.DELTA,
                protocol_version=2,
                delta_enabled=True,
                table_epoch=plan.table_epoch,
                attempt_id=plan.attempt_id,
                base_version=plan.base_version,
                target_version=1,
                group_epoch=0,
                manifest=bad_entries,
                manifest_digest=manifest_digest(bad_entries),
                plan=plan.encodings_bytes(),
                tensor_count=1,
            )
        packer_plan = plan
        if scenario == "short_plan" and rank == 1:
            packer_plan = replace(plan, encodings=())
        sender = _Sender()
        packer = StreamingWeightPacker(
            table,
            packer_plan,
            source,
            sender,
            broadcast_source=(rank == 0),
            control=control,
        )
        try:
            packer.run([])
        except ProtocolError as exc:
            probe = torch.tensor([rank + 1], dtype=torch.int64)
            dist.all_reduce(probe, group=group)
            result_queue.put(
                {
                    "rank": rank,
                    "ok": True,
                    "raised": str(exc),
                    "calls": sender.calls,
                    "next_index": source._next_index,
                    "group_ok": int(probe.item()) == 3,
                }
            )
        else:
            result_queue.put(
                {"rank": rank, "ok": False, "error": "did not fail"}
            )
        dist.destroy_process_group()
    except Exception as exc:  # pragma: no cover
        import traceback

        result_queue.put(
            {
                "rank": rank,
                "ok": False,
                "error": str(exc),
                "tb": traceback.format_exc(),
            }
        )


@pytest.mark.parametrize(
    "scenario",
    [
        "encoding",
        "window",
        "control",
        "geometry",
        "source_plan",
        "short_plan",
        "bad_manifest",
    ],
)
def test_round_decision_mismatch_fails_all_ranks_before_control_or_data(scenario):
    dist_file = os.path.join(
        "/private/tmp",
        f"dsync_pack_consistency_{os.getpid()}_{time.time_ns()}",
    )
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_worker,
            args=(rank, dist_file, scenario, q),
            daemon=True,
        )
        for rank in (0, 1)
    ]
    for proc in procs:
        proc.start()
    results = []
    try:
        for _ in range(2):
            try:
                results.append(q.get(timeout=30))
            except queue_module.Empty:
                pytest.fail(
                    f"pack consistency scenario {scenario} timed out; "
                    f"exitcodes={[p.exitcode for p in procs]}"
                )
        for proc in procs:
            proc.join(timeout=10)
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
                f"rank {item.get('rank')} failed: {item.get('error')}\n"
                f"{item.get('tb', '')}"
            )
        assert item["calls"] == 0
        assert item["next_index"] == 0
        assert item["group_ok"] is True
