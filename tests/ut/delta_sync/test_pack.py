"""Tests for streaming bitmap source/window planning and weight packing."""

from __future__ import annotations

import pytest
import torch

from coda.delta_sync import bitmap
from coda.delta_sync.contribution import (
    ContributionTableBuilder,
    direct_regions,
)
from coda.delta_sync.pack import (
    StreamingBitmapSink,
    StreamingBitmapSource,
    StreamingWeightPacker,
)
from coda.delta_sync.plan import PlanMismatchError, build_plan
from coda.delta_sync.reorder import plan_tensor_windows
from coda.delta_sync.types import TensorEncoding
from coda.transfer_mesh.protocol import ManifestEntry, RoundControl, SyncMode, manifest_digest


class _FakeSender:
    def __init__(self):
        self.control = None
        self.full_calls = []
        self.delta_calls = []
        self.end_called = 0

    def broadcast_round_control(self, control):
        self.control = control

    def send_full(self, *, tensor_id, name, tensor):
        self.full_calls.append((tensor_id, name, tensor.clone()))

    def send_delta(self, *, tensor_id, name, tensor, packed_bitmap, values):
        self.delta_calls.append(
            (
                tensor_id,
                name,
                tensor.clone(),
                packed_bitmap.clone(),
                values.clone(),
            )
        )

    def send_end(self):
        self.end_called += 1

    def send_abort(self, reason=""):
        self.aborted = getattr(self, "aborted", 0) + 1
        self.abort_reason = reason


def _fixture_table():
    builder = ContributionTableBuilder()
    shapes = [(17,), (5,), (33,), (4,)]
    offsets = [0, 17, 22, 55]
    tids = []
    for index, (shape, offset) in enumerate(zip(shapes, offsets)):
        tid = builder.add_tensor(f"w{index}", shape, torch.float32)
        builder.add_regions(tid, direct_regions(0, offset, shape))
        tids.append(tid)
    table = builder.build(local_bit_lengths={0: 59})
    return table, tids


def _bitmap_with_bits(total_bits, set_bits):
    mask = torch.zeros(total_bits, dtype=torch.bool)
    if set_bits:
        mask[torch.tensor(set_bits, dtype=torch.long)] = True
    return mask, bitmap.pack_bools(mask)


def test_streaming_source_matches_local_bitmaps_and_enforces_order():
    table, (t0, t1, t2, t3) = _fixture_table()
    plan = build_plan(
        table,
        global_counts=[3, 0, 2, 1],
        global_full_flags=[False, False, False, True],
        dense_fallback_byte_ratio=10.0,
    )
    assert plan.encoding_for(t0) is TensorEncoding.DELTA
    assert plan.encoding_for(t1) is TensorEncoding.SKIP
    assert plan.encoding_for(t2) is TensorEncoding.DELTA
    assert plan.encoding_for(t3) is TensorEncoding.FULL
    mask, packed_local = _bitmap_with_bits(59, [1, 5, 16, 23, 52])
    source = StreamingBitmapSource(
        table,
        plan,
        packed_local,
        rank=0,
        world_size=1,
        reorder_rank=0,
        window_bytes=3,
        tile_bits=8,
    )
    assert source.delta_tensor_ids == (t0, t2)
    with pytest.raises(ValueError, match="deterministic order"):
        source.bitmap_for(t2)
    got0 = source.bitmap_for(t0)
    assert torch.equal(bitmap.unpack_bools(got0, 17), mask[0:17])
    with pytest.raises(ValueError, match="deterministic order"):
        source.bitmap_for(t0)
    got2 = source.bitmap_for(t2)
    assert torch.equal(bitmap.unpack_bools(got2, 33), mask[22:55])
    result = source.finish()
    counts, stats = result
    assert counts[t0] == 3
    assert counts[t2] == 2
    assert stats.windows >= 2
    # One tensor + one window bound.
    assert source.peak_resident_bitmap_bits <= (
        source.max_tensor_bitmap_bits + 3 * 8
    )


def test_streaming_source_finish_rejects_unconsumed_delta_tensors():
    table, (t0, _, t2, _) = _fixture_table()
    plan = build_plan(
        table,
        global_counts=[1, 0, 1, 0],
        dense_fallback_byte_ratio=10.0,
    )
    _mask, packed_local = _bitmap_with_bits(59, [0, 22])
    source = StreamingBitmapSource(
        table,
        plan,
        packed_local,
        rank=0,
        world_size=1,
        reorder_rank=0,
        window_bytes=4,
    )
    source.bitmap_for(t0)
    with pytest.raises(RuntimeError, match="remaining tensor ids"):
        source.finish()


def test_plan_tensor_windows_never_mix_tensors_and_respect_budget():
    table, (t0, _, t2, _) = _fixture_table()
    plan = build_plan(
        table,
        global_counts=[1, 0, 1, 0],
        dense_fallback_byte_ratio=10.0,
    )
    for tid in (t0, t2):
        windows = list(
            plan_tensor_windows(table, plan, tid, window_bytes=3)
        )
        assert windows
        covered = 0
        for window in windows:
            assert 0 < window.payload_bytes() <= 3
            assert {block.tensor_id for block in window.blocks} == {tid}
            covered += sum(block.bit_length for block in window.blocks)
        assert covered == table.tensor(tid).numel


def test_streaming_packer_packs_full_skip_and_delta_tensors():
    table, (t0, t1, t2, t3) = _fixture_table()
    plan = build_plan(
        table,
        global_counts=[3, 0, 2, 1],
        global_full_flags=[False, False, False, True],
        dense_fallback_byte_ratio=10.0,
    )
    mask, packed_local = _bitmap_with_bits(59, [1, 5, 16, 23, 52])
    source = StreamingBitmapSource(
        table,
        plan,
        packed_local,
        rank=0,
        world_size=1,
        reorder_rank=0,
        window_bytes=3,
        tile_bits=8,
    )
    sender = _FakeSender()
    packer = StreamingWeightPacker(
        table,
        plan,
        source,
        sender,
        broadcast_source=True,
    )
    gen = torch.Generator().manual_seed(11)
    tensors = {
        table.tensor(tid).hf_name: torch.randn(
            table.tensor(tid).shape, generator=gen, dtype=torch.float32
        )
        for tid in (t0, t1, t2, t3)
    }
    exported = [(name, tensors[name]) for name in (
        "w0", "w1", "w2", "w3"
    )]
    stats = packer.run(exported)
    assert sender.control is None
    assert sender.end_called == 1
    assert stats.skip_tensors == 1
    assert stats.full_tensors == 1
    assert stats.delta_tensors == 2
    assert stats.full_bytes == 4 * 4
    assert stats.delta_bitmap_bytes == 3 + 5
    assert stats.delta_value_bytes == (3 + 2) * 4
    assert [call[0] for call in sender.full_calls] == [t3]
    assert torch.equal(sender.full_calls[0][2], tensors["w3"])
    assert [call[0] for call in sender.delta_calls] == [t0, t2]
    for (tid, name, tensor, packed_bitmap, values), (start, end) in zip(
        sender.delta_calls, [(0, 17), (22, 55)]
    ):
        assert name == table.tensor(tid).hf_name
        expected_mask = mask[start:end]
        assert torch.equal(
            bitmap.unpack_bools(packed_bitmap, end - start), expected_mask
        )
        expected_values = tensor.reshape(-1)[expected_mask]
        assert torch.equal(values, expected_values)


def test_streaming_packer_popcount_mismatch_raises_plan_mismatch():
    table, (t0, _, _, _) = _fixture_table()
    # Actual changes in t0 are 3 but plan pretends 4.
    plan = build_plan(
        table,
        global_counts=[4, 0, 0, 0],
        dense_fallback_byte_ratio=10.0,
    )
    _mask, packed_local = _bitmap_with_bits(59, [1, 5, 16])
    source = StreamingBitmapSource(
        table,
        plan,
        packed_local,
        rank=0,
        world_size=1,
        reorder_rank=0,
        window_bytes=4,
        tile_bits=8,
    )
    sender = _FakeSender()
    packer = StreamingWeightPacker(
        table, plan, source, sender, broadcast_source=True
    )
    tensors = [
        ("w0", torch.zeros(17)),
        ("w1", torch.zeros(5)),
        ("w2", torch.zeros(33)),
        ("w3", torch.zeros(4)),
    ]
    with pytest.raises(PlanMismatchError, match="popcount"):
        packer.run(tensors)


def test_non_broadcast_source_consumes_without_packing(monkeypatch):
    table, (t0, *_rest) = _fixture_table()
    plan = build_plan(
        table,
        global_counts=[3, 0, 0, 0],
        dense_fallback_byte_ratio=10.0,
    )

    class _StubSource:
        rank = 1
        reorder_rank = 0
        world_size = 2
        window_bytes = 4
        tile_bits = 8
        group = None
        is_reorder_rank = False

        def __init__(self, table, plan):
            self.seen = []
            self.finished = False
            self.decision = None
            self.table = table
            self.plan = plan
            self.delta_tensor_ids = (t0,)

        def bitmap_for(self, tensor_id):
            self.seen.append(tensor_id)
            return None

        def finish(self):
            self.finished = True

        def bind_decision(self, decision):
            self.decision = decision

    import coda.delta_sync.pack as pack_mod

    monkeypatch.setattr(
        pack_mod, "agree_round_decision", lambda decision, **kwargs: decision
    )
    source = _StubSource(table, plan)
    sender = _FakeSender()
    packer = StreamingWeightPacker(
        table, plan, source, sender, broadcast_source=False
    )
    stats = packer.run(
        [
            ("w0", torch.zeros(17)),
            ("w1", torch.zeros(5)),
            ("w2", torch.zeros(33)),
            ("w3", torch.zeros(4)),
        ]
    )
    assert source.seen == [t0]
    assert source.finished is True
    assert sender.full_calls == []
    assert sender.delta_calls == []
    assert sender.end_called == 1
    assert stats.delta_tensors == 0

def _control_for_table(table, plan, table_epoch=0, attempt_id=0):
    entries = [
        ManifestEntry(
            tensor_id=spec.tensor_id,
            hf_name=spec.hf_name,
            shape=tuple(spec.shape),
            dtype=str(spec.dtype),
        )
        for spec in table.tensors
    ]
    return RoundControl(
        sync_mode=SyncMode.DELTA,
        protocol_version=2,
        delta_enabled=True,
        table_epoch=table_epoch,
        attempt_id=attempt_id,
        base_version=plan.base_version,
        target_version=1,
        group_epoch=0,
        manifest=entries,
        manifest_digest=manifest_digest(entries),
        plan=plan.encodings_bytes(),
        tensor_count=len(entries),
    )


@pytest.mark.parametrize(
    "variant",
    ["short", "extra", "order", "dtype"],
)
def test_packer_manifest_order_completeness_dtype_and_no_success_end(variant):
    table, (t0, t1, t2, t3) = _fixture_table()
    plan = build_plan(
        table,
        global_counts=[3, 0, 2, 1],
        global_full_flags=[False, False, False, True],
        dense_fallback_byte_ratio=10.0,
    )
    _mask, packed_local = _bitmap_with_bits(59, [1, 5, 16, 23, 52])
    source = StreamingBitmapSource(
        table,
        plan,
        packed_local,
        rank=0,
        world_size=1,
        reorder_rank=0,
        window_bytes=3,
        tile_bits=8,
    )
    sender = _FakeSender()
    control = _control_for_table(table, plan)
    packer = StreamingWeightPacker(
        table,
        plan,
        source,
        sender,
        broadcast_source=True,
        control=control,
    )
    gen = torch.Generator().manual_seed(3)
    tensors = [
        torch.randn(table.tensor(tid).shape, generator=gen, dtype=torch.float32)
        for tid in (t0, t1, t2, t3)
    ]
    exported = [
        ("w0", tensors[0]),
        ("w1", tensors[1]),
        ("w2", tensors[2]),
        ("w3", tensors[3]),
    ]
    if variant == "short":
        exported = exported[:-1]
    elif variant == "extra":
        exported = exported + [("w3", tensors[3])]
    elif variant == "order":
        exported = [exported[1], exported[0]] + exported[2:]
    elif variant == "dtype":
        exported = [("w0", tensors[0].to(torch.float16))] + exported[1:]
    with pytest.raises(PlanMismatchError):
        packer.run(exported)
    assert sender.end_called == 0
    assert getattr(sender, "aborted", 0) == 1
    assert sender.control is control

def test_packer_consumes_lazy_export_generator_in_lockstep():
    table, (t0, t1, t2, t3) = _fixture_table()
    plan = build_plan(
        table,
        global_counts=[3, 0, 2, 1],
        global_full_flags=[False, False, False, True],
        dense_fallback_byte_ratio=10.0,
    )
    _mask, packed_local = _bitmap_with_bits(59, [1, 5, 16, 23, 52])
    source = StreamingBitmapSource(
        table,
        plan,
        packed_local,
        rank=0,
        world_size=1,
        reorder_rank=0,
        window_bytes=3,
        tile_bits=8,
    )

    events = []

    class _EventSender(_FakeSender):
        def send_full(self, **kwargs):
            events.append(("send_full", kwargs["name"]))
            super().send_full(**kwargs)

        def send_delta(self, **kwargs):
            events.append(("send_delta", kwargs["name"]))
            super().send_delta(**kwargs)

        def send_end(self):
            events.append(("send_end", None))
            super().send_end()

    sender = _EventSender()
    packer = StreamingWeightPacker(
        table, plan, source, sender, broadcast_source=True
    )
    gen = torch.Generator().manual_seed(5)
    names = ["w0", "w1", "w2", "w3"]
    shapes = [table.tensor(spec.tensor_id).shape for spec in table.tensors]

    def export_generator():
        for name, shape in zip(names, shapes):
            events.append(("yield", name))
            yield name, torch.randn(shape, generator=gen, dtype=torch.float32)

    packer.run(export_generator())
    assert events == [
        ("yield", "w0"),
        ("send_delta", "w0"),
        ("yield", "w1"),
        ("yield", "w2"),
        ("send_delta", "w2"),
        ("yield", "w3"),
        ("send_full", "w3"),
        ("send_end", None),
    ]


def test_packer_abort_cleanup_failure_preserves_error_and_marks_dirty(caplog):
    table, (t0, t1, t2, t3) = _fixture_table()
    plan = build_plan(
        table,
        global_counts=[3, 0, 2, 1],
        global_full_flags=[False, False, False, True],
        dense_fallback_byte_ratio=10.0,
    )
    _mask, packed_local = _bitmap_with_bits(59, [1, 5, 16, 23, 52])
    source = StreamingBitmapSource(
        table,
        plan,
        packed_local,
        rank=0,
        world_size=1,
        reorder_rank=0,
        window_bytes=3,
        tile_bits=8,
    )

    class _CleanupFailingSender(_FakeSender):
        def __init__(self):
            super().__init__()
            self.dirty_reasons = []

        def send_abort(self, reason=""):
            raise RuntimeError("abort transport failed")

        def mark_dirty(self, reason=""):
            self.dirty_reasons.append(reason)

    sender = _CleanupFailingSender()
    control = _control_for_table(table, plan)
    packer = StreamingWeightPacker(
        table, plan, source, sender, broadcast_source=True, control=control
    )
    with caplog.at_level("ERROR"):
        with pytest.raises(PlanMismatchError):
            packer.run([("w0", torch.zeros(17))])
    assert sender.end_called == 0
    assert sender.dirty_reasons and "abort transport failed" in sender.dirty_reasons[0]
    assert "failed to send abort frame" in caplog.text


def test_bf16_sender_compaction_preserves_raw_bit_patterns():
    import coda.delta_sync.pack as pack_mod

    patterns = torch.tensor(
        [0, -32768, 1, -1, 32705, 32706, 32641, -63, 16256, -16384],
        dtype=torch.int16,
    )
    tensor = patterns.view(torch.bfloat16)
    masks = [
        torch.ones(patterns.numel(), dtype=torch.bool),
        torch.tensor([False, True, False, True, True, False, True, True, False, True]),
        torch.zeros(patterns.numel(), dtype=torch.bool),
    ]
    for mask in masks:
        packed = bitmap.pack_bools(mask)
        k = int(mask.sum().item())
        for tile_bits in (1, 3, 16):
            out = pack_mod._select_changed_values(
                tensor, packed, patterns.numel(), k, tile_bits=tile_bits
            )
            assert out.dtype == torch.bfloat16
            assert torch.equal(out.view(torch.int16), patterns[mask])
