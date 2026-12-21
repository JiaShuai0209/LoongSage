"""Micro-benchmarks for delta-sync training hooks and sender packing.

Runs on CPU (smoke timing only) or a single CUDA device.  Reports time per
stage, CUDA peak-memory delta, and profiler kernel-launch counts.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from coda.delta_sync import bitmap, kernels
from coda.delta_sync.contribution import ContributionTableBuilder, direct_regions
from coda.delta_sync.pack import (
    StreamingBitmapSink,
    _select_changed_values,
)
from coda.delta_sync.plan import choose_delta_encoding
from coda.delta_sync.tracker import DeltaBitmapTracker, ShardEntry
from coda.transfer_mesh.protocol import (
    ManifestEntry,
    RoundControl,
    SyncMode,
    manifest_digest,
)
from coda.transfer_mesh.channel import TransferMeshChannel
from coda.transfer_mesh.topology import Role


class _MutatingOptimizer(torch.optim.Optimizer):
    def __init__(self, params):
        super().__init__(params, {"lr": 0.0})
        self.new_value = None

    def step(self, closure=None):
        del closure
        if self.new_value is not None:
            with torch.no_grad():
                for group in self.param_groups:
                    for param in group["params"]:
                        param.copy_(self.new_value)
        return None


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _peak_allocated() -> int:
    if torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return 0


def _run_timed(fn, *, profile: bool = False):
    _sync()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    before = _peak_allocated()
    start = time.perf_counter()
    launches = 0
    if profile:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities) as prof:
            result = fn()
        launches = sum(
            1
            for event in prof.events()
            if str(getattr(event, "device_type", "")).endswith("CUDA")
            and str(getattr(event, "name", "")) not in {"cudaLaunchKernel"}
        )
        # On CPU there are no CUDA kernels; report ATen operator events instead.
        if not torch.cuda.is_available():
            launches = sum(
                1
                for event in prof.events()
                if str(getattr(event, "device_type", "")).endswith("CPU")
                and "aten::" in str(getattr(event, "name", ""))
            )
    else:
        result = fn()
    _sync()
    seconds = time.perf_counter() - start
    peak = max(0, _peak_allocated() - before)
    return result, seconds, peak, launches


def _make_bitmap(numel: int, ratio: float, device: torch.device) -> torch.Tensor:
    if ratio <= 0:
        return torch.zeros(bitmap.packed_bytes(numel), dtype=torch.uint8, device=device)
    if ratio >= 1:
        return torch.full((bitmap.packed_bytes(numel),), 0xFF, dtype=torch.uint8, device=device)
    mask = (torch.rand(numel, device=device) < ratio).to(torch.uint8)
    padded = torch.zeros(bitmap.packed_bytes(numel) * 8, dtype=torch.uint8, device=device)
    padded[:numel] = mask
    return bitmap.pack_bools(padded.bool())


def bench_hook(numel: int, dtype: torch.dtype, ratio: float, profile: bool):
    device = _device()
    old = torch.randn(numel, dtype=dtype, device=device)
    new = old.clone()
    if ratio >= 1:
        new = torch.randn_like(old)
    elif ratio > 0:
        mask = torch.rand(numel, device=device) < ratio
        new[mask] = torch.randn(int(mask.sum().item()), dtype=dtype, device=device)
    param = torch.nn.Parameter(old.clone())
    opt = _MutatingOptimizer([param])
    entry = ShardEntry(
        shard_id=0,
        optimizer_shard=param,
        gbuf_idx=0,
        bucket_id=0,
        gbuf_local_range=(0, numel),
        param_range=(0, numel),
        view_dtype=torch.int16 if dtype is torch.bfloat16 else torch.int32,
    )
    tracker = DeltaBitmapTracker(opt, [entry]).attach()
    opt.new_value = new

    def run():
        tracker.begin_step()
        opt.step()
        tracker.end_step(True)
        tracker.commit_round()

    _, seconds, peak, launches = _run_timed(run, profile=profile)
    per_1e9 = seconds * (1_000_000_000 / max(1, numel))
    return seconds, per_1e9, peak, launches


def _table_for(numel: int, dtype: torch.dtype):
    builder = ContributionTableBuilder()
    tid = builder.add_tensor("w", (numel,), dtype)
    builder.add_regions(tid, direct_regions(0, 0, (numel,)))
    return builder.build(), tid


def bench_sink(numel: int, dtype: torch.dtype, ratio: float, profile: bool):
    device = _device()
    table, tid = _table_for(numel, dtype)
    packed = _make_bitmap(numel, ratio, device)
    sink = StreamingBitmapSink(table, device=device)

    def run():
        sink.begin_tensor(tid)
        if hasattr(sink, "write_packed_box"):
            sink.write_packed_box(tid, 0, (numel,), (1,), packed, numel)
        else:
            sink.write_box(tid, 0, (numel,), (1,), bitmap.unpack_bools(packed, numel))
        return sink.take_packed(tid)

    out, seconds, peak, launches = _run_timed(run, profile=profile)
    assert out.numel() == bitmap.packed_bytes(numel)
    return seconds, peak, launches


def bench_select(numel: int, dtype: torch.dtype, ratio: float, profile: bool):
    device = _device()
    tensor = torch.randn(numel, dtype=dtype, device=device)
    packed = _make_bitmap(numel, ratio, device)
    k = int(bitmap.unpack_bools(packed, numel).sum().item())

    def run():
        return _select_changed_values(tensor, packed, numel, k)

    out, seconds, peak, launches = _run_timed(run, profile=profile)
    assert out.numel() == k
    return seconds, peak, launches


def _sender_channel(buffer_size_bytes: int):
    return TransferMeshChannel(
        master_addr="127.0.0.1",
        addr="127.0.0.1",
        gpu_id=0,
        world_size=1,
        rank=0,
        role=Role.SENDER,
        src_rank=0,
        buffer_size_bytes=buffer_size_bytes,
        device=str(_device()),
        reuse_buffer=True,
        mode="C",
    )


def bench_send_delta(numel: int, dtype: torch.dtype, ratio: float, profile: bool):
    device = _device()
    tensor = torch.randn(numel, dtype=dtype, device=device)
    packed = _make_bitmap(numel, ratio, device)
    k = int(bitmap.unpack_bools(packed, numel).sum().item())
    elem_bytes = tensor.element_size()
    total = packed.numel() + k * elem_bytes
    ch = _sender_channel(max(total + 64, 1024))
    entry = ManifestEntry(0, "w", (numel,), str(dtype))
    control = RoundControl(
        sync_mode=SyncMode.DELTA,
        protocol_version=3,
        delta_enabled=True,
        table_epoch=0,
        attempt_id=0,
        base_version=0,
        target_version=1,
        group_epoch=0,
        manifest=[entry],
        manifest_digest=manifest_digest([entry]),
        plan=bytes([1]),
        tensor_count=1,
    )
    ch.broadcast_round_control(control)

    if hasattr(ch, "send_delta_inplace"):
        def run():
            ch.send_delta_inplace(
                tensor_id=0, name="w", tensor=tensor, packed_bitmap=packed,
                value_count=k,
            )

        out, seconds, peak, launches = _run_timed(run, profile=profile)
        assert ch.get_byte_stats().delta_bytes == total
    else:
        values = _select_changed_values(tensor, packed, numel, k)

        def run():
            ch.send_delta(
                tensor_id=0, name="w", tensor=tensor,
                packed_bitmap=packed, values=values,
            )

        out, seconds, peak, launches = _run_timed(run, profile=profile)
        assert ch.get_byte_stats().delta_bytes == total
    ch.close()
    return seconds, peak, launches


def bench_index_encoding(numel: int, ratios=(0.0005, 0.01, 0.08)):
    device = _device()
    for ratio in ratios:
        packed = _make_bitmap(numel, ratio, device)
        k = int(bitmap.unpack_bools(packed, numel).sum().item())
        elem_bytes = 2
        bitmap_bytes = packed.numel()
        index_bytes = k * 4
        enc = choose_delta_encoding(numel, k)
        tensor = torch.randn(numel, dtype=torch.bfloat16, device=device)
        out = torch.zeros(index_bytes, dtype=torch.uint8, device=device)

        def run_bitmap():
            view = torch.empty(bitmap_bytes + k * elem_bytes, dtype=torch.uint8, device=device)
            view[:bitmap_bytes].copy_(packed)
            kernels.select_changed_into(tensor, packed, numel, k, view[bitmap_bytes:])

        def run_index():
            view = torch.empty(index_bytes + k * elem_bytes, dtype=torch.uint8, device=device)
            kernels.bitmap_to_indices_into(packed, numel, k, view[:index_bytes], 4)
            kernels.select_changed_into(tensor, packed, numel, k, view[index_bytes:])

        _, bitmap_s, bitmap_peak, _ = _run_timed(run_bitmap)
        _, index_s, index_peak, _ = _run_timed(run_index)
        print(
            f"encoding numel={numel} ratio={ratio} k={k} chosen={enc.name} "
            f"bitmap_bytes={bitmap_bytes + k * elem_bytes} "
            f"index_bytes={index_bytes + k * elem_bytes} "
            f"bitmap_s={bitmap_s:.6f} index_s={index_s:.6f} "
            f"peak_bitmap={bitmap_peak} peak_index={index_peak}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true", help="also collect profiler launch counts")
    args = parser.parse_args()

    cuda = torch.cuda.is_available()
    hook_numel = 10_000_000 if cuda else 1_000_000
    sizes = [1_000_000, 100_000_000, 1_000_000_000] if cuda else [100_000, 1_000_000, 10_000_000]
    print(f"device={'cuda' if cuda else 'cpu'} hook_numel={hook_numel} sizes={sizes}")

    bench_index_encoding(1_000_000 if not cuda else 100_000_000)

    for dtype in (torch.bfloat16, torch.float32):
        for ratio in (0.01, 0.5):
            seconds, per_1e9, peak, launches = bench_hook(
                hook_numel, dtype, ratio, args.profile
            )
            print(
                f"hook dtype={dtype} ratio={ratio} seconds={seconds:.6f} "
                f"per_1e9={per_1e9:.6f}s peak_bytes={peak} launches={launches}"
            )

    for numel in sizes:
        for dtype in (torch.bfloat16, torch.float32):
            seconds, peak, launches = bench_sink(numel, dtype, 0.01, args.profile)
            print(
                f"sink numel={numel} dtype={dtype} seconds={seconds:.6f} "
                f"peak_bytes={peak} launches={launches}"
            )
        seconds, peak, launches = bench_select(numel, torch.bfloat16, 0.01, args.profile)
        print(
            f"select numel={numel} dtype=torch.bfloat16 seconds={seconds:.6f} "
            f"peak_bytes={peak} launches={launches}"
        )
        seconds, peak, launches = bench_send_delta(numel, torch.bfloat16, 0.01, args.profile)
        print(
            f"send_delta numel={numel} dtype=torch.bfloat16 seconds={seconds:.6f} "
            f"peak_bytes={peak} launches={launches}"
        )


if __name__ == "__main__":
    main()
