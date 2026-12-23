"""Receiver-side recording/direct-write tests with the fake SGLang model."""

from __future__ import annotations

import pytest
import torch

from coda.backends.sglang import channel_loader
from coda.backends.sglang import direct_write
from coda.backends.sglang.direct_write import (
    ApplyResult,
    LayoutError,
    ProtocolError,
    Recording,
    SliceTarget,
    StreamError,
    apply_stream,
    compare_model_state_bytes,
    snapshot_model_state,
    audit_model,
    record_full_load,
)
from coda.delta_sync import bitmap, kernels
from coda.delta_sync.types import TensorEncoding
from coda.transfer_mesh.channel import ChannelMeta
from coda.transfer_mesh.protocol import (
    LEGACY_PROTOCOL_VERSION,
    PROTOCOL_VERSION,
    ManifestEntry,
    MetaFrame,
    RoundControl,
    SyncMode,
    TensorSpec,
    manifest_digest,
)
from coda.transfer_mesh.topology import RankInfo
from tests.ut.backends.sglang._fake_sglang_model import (
    EMBED_HIDDEN,
    EMBED_PADDED,
    EMBED_VOCAB,
    MANIFEST_ENTRIES,
    STATIC_EXCLUDED,
    FakeSGLangModel,
    FakeSGLangModelV4,
    clone_sources,
    make_fake_sources,
    sources_to_dict,
)


def _record(model=None, seed=0):
    model = model or FakeSGLangModelV4(tp_rank=0, tp_size=2)
    sources = make_fake_sources(seed)
    recording = record_full_load(
        model,
        sources,
        manifest=MANIFEST_ENTRIES,
        table_epoch=7,
        static_excluded=STATIC_EXCLUDED,
        expected_device="cpu",
    )
    return model, sources, recording


def _encode_frame(specs_and_payloads, *, table_epoch, attempt_id=1, is_end=False):
    payload_parts = []
    specs = []
    cursor = 0
    for name, shape, dtype, encoding, kind, bitmap_packed, values in specs_and_payloads:
        if kind in ("delta", "delta_index"):
            packed_bytes = bitmap_packed.numel()
            values_raw = values.contiguous().view(torch.uint8)
            payload_parts.append(bitmap_packed)
            payload_parts.append(values_raw)
            specs.append(
                TensorSpec(
                    name=name,
                    shape=shape,
                    offset=cursor,
                    dtype=str(dtype),
                    tensor_id=MANIFEST_ENTRIES_BY_NAME[name].tensor_id,
                    encoding=(
                        TensorEncoding.DELTA
                        if kind == "delta"
                        else TensorEncoding.DELTA_INDEX
                    ),
                    bit_length=shape[0] * shape[1] if len(shape) == 2 else shape[0],
                    value_count=values.numel(),
                    bitmap_offset=cursor,
                    value_offset=cursor + packed_bytes,
                )
            )
            cursor += packed_bytes + values_raw.numel()
        else:
            raw = values.contiguous().view(torch.uint8)
            payload_parts.append(raw)
            numel = 1
            for dim in shape:
                numel *= dim
            specs.append(
                TensorSpec(
                    name=name,
                    shape=shape,
                    offset=cursor,
                    dtype=str(dtype),
                    tensor_id=MANIFEST_ENTRIES_BY_NAME[name].tensor_id,
                    encoding=TensorEncoding.FULL,
                    bit_length=numel,
                    value_count=numel,
                    bitmap_offset=cursor,
                    value_offset=cursor,
                )
            )
            cursor += raw.numel()
    payload = (
        torch.cat(payload_parts)
        if payload_parts
        else torch.empty(0, dtype=torch.uint8)
    )
    meta = MetaFrame(
        is_end=is_end,
        tensor_specs=specs,
        payload_numel=payload.numel(),
        protocol_version=PROTOCOL_VERSION,
        sync_mode=SyncMode.DELTA,
        table_epoch=table_epoch,
        attempt_id=attempt_id,
        base_version=0,
        target_version=1,
        bucket_seq=0,
    )
    return payload, meta


MANIFEST_ENTRIES_BY_NAME = {
    entry.hf_name: entry for entry in MANIFEST_ENTRIES
}


def _build_frames(old_sources, new_sources, encodings, table_epoch, attempt_id=1):
    old_map = sources_to_dict(old_sources)
    new_map = sources_to_dict(new_sources)
    pieces = []
    for entry in MANIFEST_ENTRIES:
        encoding = encodings[entry.tensor_id]
        if encoding is TensorEncoding.SKIP:
            continue
        old = old_map[entry.hf_name]
        new = new_map[entry.hf_name]
        if encoding in (TensorEncoding.DELTA, TensorEncoding.DELTA_INDEX):
            old_bits = old.reshape(-1).view(torch.int32)
            new_bits = new.reshape(-1).view(torch.int32)
            changed = old_bits != new_bits
            packed = bitmap.pack_bools(changed)
            values = new.reshape(-1)[changed]
            if encoding is TensorEncoding.DELTA_INDEX:
                positions = torch.nonzero(changed, as_tuple=False).squeeze(1)
                mask_payload = positions.to(torch.int32).contiguous().view(torch.uint8)
                kind = "delta_index"
            else:
                mask_payload = packed
                kind = "delta"
            pieces.append(
                (
                    entry.hf_name,
                    entry.shape,
                    new.dtype,
                    encoding,
                    kind,
                    mask_payload,
                    values,
                )
            )
        else:
            pieces.append(
                (
                    entry.hf_name,
                    entry.shape,
                    new.dtype,
                    encoding,
                    "full",
                    None,
                    new.reshape(-1).contiguous(),
                )
            )
    data_frame = _encode_frame(
        pieces, table_epoch=table_epoch, attempt_id=attempt_id, is_end=False
    )
    end_frame = _encode_frame(
        [], table_epoch=table_epoch, attempt_id=attempt_id, is_end=True
    )
    return [data_frame, end_frame]


def _control_for(recording, encodings, attempt_id=1):
    return RoundControl(
        sync_mode=SyncMode.DELTA,
        protocol_version=PROTOCOL_VERSION,
        table_epoch=recording.table_epoch,
        attempt_id=attempt_id,
        base_version=0,
        target_version=1,
        manifest=list(MANIFEST_ENTRIES),
        manifest_digest=recording.manifest_digest,
        plan=bytes(int(enc.value) for enc in encodings),
        tensor_count=len(encodings),
    )


def _state_bytes(model):
    result = {}
    for name, param in model.named_parameters():
        result[name] = param.detach().cpu().contiguous().view(torch.uint8).clone()
    for name, buf in model.named_buffers():
        result[f"buffer:{name}"] = buf.detach().cpu().contiguous().view(torch.uint8).clone()
    return result


def _assert_states_bitwise_equal(a, b):
    sa = _state_bytes(a)
    sb = _state_bytes(b)
    assert set(sa) == set(sb)
    for name in sa:
        assert torch.equal(sa[name], sb[name]), f"state mismatch in {name}"


def _full_reference(new_sources, tp_rank=0, tp_size=2):
    model = FakeSGLangModelV4(tp_rank=tp_rank, tp_size=tp_size)
    model.load_weights(new_sources)
    return model


def test_full_recording_then_delta_apply_matches_full_reload_bitwise():
    model, old_sources, recording = _record()
    assert recording.coverage_ok, recording.invalid_reasons
    assert recording.load_calls_post_load is True
    assert set(recording.targets_by_param) == {
        "col.weight",
        "row.weight",
        "embed.weight",
    }
    assert "rewrite.weight" in recording.non_direct_names
    assert ("compressor.wgate", "compressor.wkv") in recording.dependency_groups

    new_sources = clone_sources(old_sources)
    new_map = sources_to_dict(new_sources)
    # col.weight: changes both inside rank0's column slice and outside it.
    new_map["col.weight"][0, 0] += 100.0
    new_map["col.weight"][2, 3] += 100.0
    new_map["col.weight"][3, 1] += 100.0
    # row.weight stays identical -> SKIP.
    # embed.weight changes plus padding fill must remain zero.
    new_map["embed.weight"][0, 0] += 50.0
    new_map["embed.weight"][9, 3] += 50.0
    # dependency group compressor.wkv/wgate changes.
    new_map["compressor.wkv"][0, 1] += 25.0
    new_map["compressor.wgate"][1, 2] += 25.0
    # rewrite loader copy + mul_ stays FULL.
    new_map["rewrite.weight"][1, 1] += 7.0

    encodings = (
        TensorEncoding.DELTA,  # col.weight
        TensorEncoding.SKIP,  # row.weight
        TensorEncoding.DELTA,  # embed.weight
        TensorEncoding.FULL,  # compressor.wkv
        TensorEncoding.FULL,  # compressor.wgate
        TensorEncoding.FULL,  # rewrite.weight
    )
    frames = _build_frames(old_sources, new_sources, encodings, recording.table_epoch)
    control = _control_for(recording, encodings)
    before_load = model.load_weights_calls
    before_post = model.post_load_calls
    result = apply_stream(
        model,
        frames,
        recording,
        control=control,
        expected_device="cpu",
    )
    assert isinstance(result, ApplyResult)
    assert result.end_seen is True
    assert result.loader_tensors == 3  # wkv + wgate + rewrite
    assert result.post_load_weights_called is True
    assert model.post_load_calls == before_post + 1
    assert model.load_weights_calls == before_load + 1

    reference = _full_reference(new_sources)
    _assert_states_bitwise_equal(model, reference)
    # Embedding padding rows stay zero.
    assert torch.count_nonzero(model.embed.weight[EMBED_VOCAB:]) == 0
    # Row slice had no change and was SKIPped.
    assert torch.equal(model.row.weight, reference.row.weight)


def test_apply_stream_rechecks_derived_cache_each_delta_round():
    model, old_sources, recording = _record()
    new_sources = clone_sources(old_sources)
    new_map = sources_to_dict(new_sources)
    new_map["col.weight"][0, 0] += 7.0
    encodings = (
        TensorEncoding.DELTA,
        TensorEncoding.SKIP,
        TensorEncoding.SKIP,
        TensorEncoding.SKIP,
        TensorEncoding.SKIP,
        TensorEncoding.SKIP,
    )
    frames = _build_frames(old_sources, new_sources, encodings, recording.table_epoch)
    control = _control_for(recording, encodings)
    # A cache created lazily after recording must be detected before delta writes.
    model.col._hc_attn_tf32_parts = torch.zeros(1)
    with pytest.raises(direct_write.DirectWriteError, match="receiver preflight failed"):
        apply_stream(
            model,
            frames,
            recording,
            control=control,
            expected_device="cpu",
        )


def test_pure_direct_round_still_calls_post_load_weights_and_refreshes_cache():
    model, old_sources, recording = _record()
    new_sources = clone_sources(old_sources)
    new_map = sources_to_dict(new_sources)
    new_map["col.weight"][0, 0] += 123.0
    new_map["col.weight"][2, 1] += 123.0
    encodings = (
        TensorEncoding.DELTA,
        TensorEncoding.SKIP,
        TensorEncoding.SKIP,
        TensorEncoding.SKIP,
        TensorEncoding.SKIP,
        TensorEncoding.SKIP,
    )
    frames = _build_frames(old_sources, new_sources, encodings, recording.table_epoch)
    control = _control_for(recording, encodings)
    before_load = model.load_weights_calls
    before_post = model.post_load_calls
    result = apply_stream(
        model,
        frames,
        recording,
        control=control,
        expected_device="cpu",
    )
    assert result.loader_tensors == 0
    assert model.load_weights_calls == before_load  # pure direct: no loader call
    assert model.post_load_calls == before_post + 1  # M2 regression
    assert result.post_load_weights_called is True
    expected_cache = model.col.weight.detach().to(torch.bfloat16)
    assert torch.equal(model.derived_cache, expected_cache)
    reference = _full_reference(new_sources)
    _assert_states_bitwise_equal(model, reference)


@pytest.mark.parametrize("mutation", ["data_ptr", "shape"])
def test_layout_change_after_recording_raises_before_applying(mutation):
    model, old_sources, recording = _record()
    if mutation == "data_ptr":
        model.col.weight.data = torch.zeros_like(model.col.weight)
    else:
        model.col.weight = torch.nn.Parameter(torch.zeros(4, 3))
    encodings = tuple(TensorEncoding.SKIP for _ in MANIFEST_ENTRIES)
    frames = _build_frames(old_sources, old_sources, encodings, recording.table_epoch)
    control = _control_for(recording, encodings)
    with pytest.raises(LayoutError):
        apply_stream(
            model, frames, recording, control=control, expected_device="cpu"
        )


def test_table_epoch_and_manifest_digest_mismatch_raise():
    model, old_sources, recording = _record()
    new_sources = clone_sources(old_sources)
    sources_to_dict(new_sources)["col.weight"][0, 0] += 9.0
    encodings = (TensorEncoding.DELTA,) + tuple(
        TensorEncoding.SKIP for _ in MANIFEST_ENTRIES[1:]
    )
    control = _control_for(recording, encodings)
    control.table_epoch += 1
    frames = _build_frames(old_sources, new_sources, encodings, recording.table_epoch)
    with pytest.raises(ProtocolError, match="table_epoch"):
        apply_stream(
            model, frames, recording, control=control, expected_device="cpu"
        )
    control2 = _control_for(recording, encodings)
    control2.manifest_digest = "bad-digest"
    frames2 = _build_frames(old_sources, new_sources, encodings, recording.table_epoch)
    with pytest.raises(ProtocolError, match="digest"):
        apply_stream(
            model, frames2, recording, control=control2, expected_device="cpu"
        )


def test_audit_reports_first_mismatching_parameter_and_offset():
    model, old_sources, recording = _record()
    new_sources = clone_sources(old_sources)
    sources_to_dict(new_sources)["col.weight"][0, 0] += 5.0
    # Corrupt one element of the delta result; full replay must catch it.
    model.col.weight.data[1, 1] += 0.25
    expected_name = "col.weight"

    def full_loader(target):
        target.load_weights(new_sources)

    result = audit_model(model, full_loader)
    assert result.ok is False
    assert result.mismatch is not None
    assert result.mismatch.name == expected_name
    assert result.mismatch.byte_offset >= 0


def test_protocol_compat_roundtrip_empty_end_and_old_fields():
    info = RankInfo.__new__(RankInfo)
    info.__setstate__({"rank": 0, "gpu_id": 0, "ip": "127.0.0.1", "role": None})
    assert info.protocol_version == LEGACY_PROTOCOL_VERSION == 1
    entry = ManifestEntry(0, "col.weight", (4, 4), "torch.float32")
    digest = manifest_digest([entry])
    control = RoundControl(
        sync_mode=SyncMode.FULL,
        protocol_version=PROTOCOL_VERSION,
        table_epoch=3,
        manifest=[entry],
        manifest_digest=digest,
    )
    restored = RoundControl.deserialize(control.serialize())
    assert restored.table_epoch == 3 and restored.manifest_digest == digest
    frame = MetaFrame(
        is_end=True,
        protocol_version=PROTOCOL_VERSION,
        sync_mode=SyncMode.DELTA,
        attempt_id=2,
        table_epoch=3,
    )
    restored_frame = MetaFrame.deserialize(frame.serialize())
    assert restored_frame.is_end and restored_frame.attempt_id == 2
    # Empty end frame is still a frame and carries the attempt id.
    assert restored_frame.tensor_specs == []
    spec = TensorSpec(
        name="col.weight", shape=(4, 4), offset=0, dtype="torch.float32",
        tensor_id=0, encoding=TensorEncoding.FULL, bit_length=16, value_count=16,
    )
    assert MetaFrame.deserialize(MetaFrame(tensor_specs=[spec]).serialize()).tensor_specs[0] == spec

def test_payload_and_end_same_frame_and_early_loader_return_raises():
    model, old_sources, recording = _record()
    new_sources = clone_sources(old_sources)
    sources_to_dict(new_sources)["col.weight"][0, 0] += 3.0
    encodings = (TensorEncoding.DELTA,) + tuple(
        TensorEncoding.SKIP for _ in MANIFEST_ENTRIES[1:]
    )
    frames = _build_frames(old_sources, new_sources, encodings, recording.table_epoch)
    payload, meta = frames[0]
    meta.is_end = True  # payload and end marker in the same frame
    control = _control_for(recording, encodings)
    result = apply_stream(
        model, [(payload, meta)], recording, control=control, expected_device="cpu"
    )
    assert result.end_seen is True
    assert result.post_load_weights_called is True
    reference = _full_reference(new_sources)
    _assert_states_bitwise_equal(model, reference)

    # A loader returning early without consuming the end frame must fail.
    model2, old2, recording2 = _record()
    before_post = model2.post_load_calls
    model2.load_weights = lambda weights: None
    enc_full = tuple(
        TensorEncoding.FULL if entry.hf_name == "rewrite.weight" else TensorEncoding.SKIP
        for entry in MANIFEST_ENTRIES
    )
    frames_full = _build_frames(old2, old2, enc_full, recording2.table_epoch)
    control_full = _control_for(recording2, enc_full)
    with pytest.raises(StreamError, match="returned before"):
        apply_stream(
            model2,
            frames_full,
            recording2,
            control=control_full,
            expected_device="cpu",
        )
    assert model2.post_load_calls == before_post


def _full_frames(sources, *, table_epoch, attempt_id):
    payload_parts = []
    specs = []
    cursor = 0
    for entry in MANIFEST_ENTRIES:
        tensor = sources_to_dict(sources)[entry.hf_name]
        raw = tensor.reshape(-1).contiguous().view(torch.uint8)
        payload_parts.append(raw)
        numel = tensor.numel()
        specs.append(
            TensorSpec(
                name=entry.hf_name,
                shape=entry.shape,
                offset=cursor,
                dtype=entry.dtype,
                tensor_id=entry.tensor_id,
                encoding=TensorEncoding.FULL,
                bit_length=numel,
                value_count=numel,
                bitmap_offset=cursor,
                value_offset=cursor,
            )
        )
        cursor += raw.numel()
    payload = torch.cat(payload_parts)
    data_meta = MetaFrame(
        is_end=False,
        tensor_specs=specs,
        payload_numel=payload.numel(),
        protocol_version=PROTOCOL_VERSION,
        sync_mode=SyncMode.FULL,
        table_epoch=table_epoch,
        attempt_id=attempt_id,
        base_version=0,
        target_version=0,
        group_epoch=0,
        bucket_seq=0,
    )
    end_meta = MetaFrame(
        is_end=True,
        tensor_specs=[],
        payload_numel=0,
        protocol_version=PROTOCOL_VERSION,
        sync_mode=SyncMode.FULL,
        table_epoch=table_epoch,
        attempt_id=attempt_id,
        base_version=0,
        target_version=0,
        group_epoch=0,
        bucket_seq=1,
    )
    return [(payload, data_meta), (torch.empty(0, dtype=torch.uint8), end_meta)]


def test_channel_loader_full_recording_then_delta_round(monkeypatch):
    monkeypatch.setattr(channel_loader, "default_expected_device", lambda: torch.device("cpu"))
    old_sources = make_fake_sources(0)
    new_sources = clone_sources(old_sources)
    sources_to_dict(new_sources)["col.weight"][0, 0] += 11.0
    manifest = list(MANIFEST_ENTRIES)
    digest = manifest_digest(manifest)

    class _FakeChannel:
        def __init__(self, control, full_items=None, frames=None):
            self.control = control
            self.full_items = full_items or []
            self.frames = frames or []
            self.receive_kwargs = []

        def receive_round_control(self, **kwargs):
            self.receive_kwargs.append(kwargs)
            return self.control

        def get_iterator(self):
            yield from self.full_items

        def iter_frames(self, **kwargs):
            yield from self.frames

    model = FakeSGLangModelV4(tp_rank=0, tp_size=2)
    full_control = RoundControl(
        sync_mode=SyncMode.FULL,
        protocol_version=PROTOCOL_VERSION,
        table_epoch=9,
        attempt_id=1,
        base_version=0,
        target_version=0,
        group_epoch=0,
        manifest=manifest,
        manifest_digest=digest,
    )
    full_meta = ChannelMeta(
        master_addr="127.0.0.1",
        world_size=1,
        train_world_size=1,
        protocol_version=PROTOCOL_VERSION,
        delta_enabled=True,
        table_epoch=9,
        attempt_id=1,
        base_version=0,
        target_version=0,
        group_epoch=0,
        sync_mode=SyncMode.FULL,
    )
    full_frames = _full_frames(old_sources, table_epoch=9, attempt_id=1)
    full_channel = _FakeChannel(full_control, frames=full_frames)
    channel_loader.load_full_round(model, full_channel, full_meta)
    assert full_channel.receive_kwargs[0]["expected_attempt_id"] == 1
    assert full_channel.receive_kwargs[0]["expected_base_version"] == 0
    assert full_channel.receive_kwargs[0]["expected_target_version"] == 0
    assert full_channel.receive_kwargs[0]["expected_group_epoch"] == 0
    recording = getattr(model, "_coda_delta_recording", None)
    assert recording is not None
    assert recording.coverage_ok, recording.invalid_reasons

    encodings = (TensorEncoding.DELTA,) + tuple(
        TensorEncoding.SKIP for _ in MANIFEST_ENTRIES[1:]
    )
    frames = _build_frames(old_sources, new_sources, encodings, 9, attempt_id=2)
    delta_control = RoundControl(
        sync_mode=SyncMode.DELTA,
        protocol_version=PROTOCOL_VERSION,
        table_epoch=9,
        attempt_id=2,
        base_version=0,
        target_version=1,
        group_epoch=0,
        manifest=manifest,
        manifest_digest=digest,
        plan=bytes(int(enc.value) for enc in encodings),
        tensor_count=len(manifest),
    )
    delta_meta = ChannelMeta(
        master_addr="127.0.0.1",
        world_size=1,
        train_world_size=1,
        protocol_version=PROTOCOL_VERSION,
        delta_enabled=True,
        table_epoch=9,
        attempt_id=2,
        base_version=0,
        target_version=1,
        group_epoch=0,
        sync_mode=SyncMode.DELTA,
    )
    before_post = model.post_load_calls
    delta_channel = _FakeChannel(delta_control, frames=frames)
    result = channel_loader.load_delta_round(model, delta_channel, delta_meta)
    assert delta_channel.receive_kwargs[0]["expected_attempt_id"] == 2
    assert delta_channel.receive_kwargs[0]["expected_base_version"] == 0
    assert delta_channel.receive_kwargs[0]["expected_target_version"] == 1
    assert delta_channel.receive_kwargs[0]["expected_group_epoch"] == 0
    assert result.post_load_weights_called is True
    assert model.post_load_calls == before_post + 1
    reference = _full_reference(new_sources)
    _assert_states_bitwise_equal(model, reference)

class _BigModel(torch.nn.Module):
    N = 2_000_000

    def __init__(self, mode):
        super().__init__()
        self.big = _BigHolder()
        self.big.weight = torch.nn.Parameter(torch.zeros(self.N, dtype=torch.float32))
        self.mode = mode

    def load_weights(self, weights):
        with torch.no_grad():
            for name, tensor in weights:
                if name != "big.weight":
                    raise KeyError(name)
                if self.mode == "full":
                    self.big.weight.copy_(tensor)
                elif self.mode == "overlap_gap":
                    self.big.weight[0:1_000_000].copy_(tensor[0:1_000_000])
                    self.big.weight[500_000:1_500_000].copy_(tensor[500_000:1_500_000])
                elif self.mode == "partial_fill":
                    self.big.weight[0:1_000_000].copy_(tensor[0:1_000_000])
                    self.big.weight[1_000_000:].fill_(0.0)
                else:
                    raise ValueError(self.mode)


class _BigHolder(torch.nn.Module):
    pass


def _big_manifest():
    return [ManifestEntry(0, "big.weight", (_BigModel.N,), "torch.float32")]


def test_exact_box_validation_large_param_normal_partial_and_overlap_gap():
    source = torch.randn(_BigModel.N, dtype=torch.float32)
    manifest = _big_manifest()
    # Normal path for a >1M-element parameter.
    model = _BigModel("full")
    rec = record_full_load(
        model,
        [("big.weight", source)],
        manifest=manifest,
        table_epoch=1,
        expected_device="cpu",
    )
    assert rec.coverage_ok, rec.invalid_reasons
    assert "big.weight" in rec.targets_by_param
    assert "big.weight" not in rec.non_direct_names
    # Partial copy + legal padding fill: source coverage is still computed
    # exactly above 1M elements, and the parameter remains direct-writable.
    model2 = _BigModel("partial_fill")
    rec2 = record_full_load(
        model2,
        [("big.weight", source)],
        manifest=manifest,
        table_epoch=1,
        expected_device="cpu",
    )
    assert "big.weight" in rec2.targets_by_param
    assert rec2.unconsumed_source_elements.get("big.weight") == 1_000_000
    # Overlap + equal-sized gap preserves total volume but must be rejected.
    model3 = _BigModel("overlap_gap")
    rec3 = record_full_load(
        model3,
        [("big.weight", source)],
        manifest=manifest,
        table_epoch=1,
        expected_device="cpu",
    )
    assert "big.weight" not in rec3.targets_by_param
    assert "big.weight" in rec3.non_direct_names
    assert any("overlapping" in reason or "covered" in reason for reason in rec3.invalid_reasons)


def test_storage_address_reuse_does_not_become_affine_source(monkeypatch):
    model = FakeSGLangModel(tp_rank=0, tp_size=2)
    manifest = [MANIFEST_ENTRIES[0]]  # col.weight, shape (4,4)
    recorder = direct_write.LoadRecorder(
        model, manifest, table_epoch=1, expected_device="cpu"
    )
    source = torch.randn(4, 4, dtype=torch.float32)
    recorder.observe_source("col.weight", source)
    stale_key = direct_write._storage_key(source)
    assert recorder._source_refs[stale_key]() is source
    del source
    import gc

    gc.collect()
    assert recorder._source_refs[stale_key]() is None

    derived = torch.randn(4, 2, dtype=torch.float32)
    real_storage_key = direct_write._storage_key

    def fake_storage_key(tensor):
        if tensor is derived:
            return stale_key
        return real_storage_key(tensor)

    monkeypatch.setattr(direct_write, "_storage_key", fake_storage_key)
    with recorder:
        with torch.no_grad():
            model.col.weight.copy_(derived)
    rec = recorder.finish()
    assert rec.slice_targets == ()
    assert "col.weight" not in rec.targets_by_param


def test_map_changed_indices_temporaries_follow_input_device(monkeypatch):
    target = SliceTarget(
        tensor_id=0,
        source_name="w",
        src_root_shape=(4, 4),
        src_starts=(0, 0),
        src_view_shape=(4, 2),
        axis_map=(0, 1),
        param_name="p",
        dst_base=0,
        dst_strides=(2, 1),
        dtype=torch.float32,
        param_storage_ptr=123,
        layout_epoch=1,
    )
    devices = []
    orig_ones = torch.ones
    orig_full = torch.full

    def checked_ones(*args, **kwargs):
        assert kwargs.get("device") is not None
        devices.append(kwargs["device"])
        return orig_ones(*args, **kwargs)

    def checked_full(*args, **kwargs):
        assert kwargs.get("device") is not None
        devices.append(kwargs["device"])
        return orig_full(*args, **kwargs)

    monkeypatch.setattr(torch, "ones", checked_ones)
    monkeypatch.setattr(torch, "full", checked_full)
    indices = torch.tensor([1, 5, 9], dtype=torch.int64)
    dst, valid = direct_write._map_changed_indices(target, indices)
    assert dst.device == indices.device and valid.device == indices.device
    assert valid.tolist() == [True, True, True]
    empty_indices = torch.empty(0, dtype=torch.int64)
    dst0, valid0 = direct_write._map_changed_indices(target, empty_indices)
    assert dst0.device == empty_indices.device and valid0.device == empty_indices.device
    assert devices


def test_post_load_called_exactly_once_for_self_calling_and_plain_models():
    # V4-style model: load_weights self-calls post_load_weights.
    model, old_sources, recording = _record()
    assert recording.load_calls_post_load is True
    assert model.post_load_calls == 1  # called inside load_weights during recording
    new_sources = clone_sources(old_sources)
    new_map = sources_to_dict(new_sources)
    new_map["col.weight"][0, 0] += 4.0
    new_map["rewrite.weight"][0, 0] += 6.0
    mixed_enc = (
        TensorEncoding.DELTA,  # col
        TensorEncoding.SKIP,
        TensorEncoding.SKIP,
        TensorEncoding.SKIP,
        TensorEncoding.SKIP,
        TensorEncoding.FULL,  # rewrite
    )
    frames = _build_frames(old_sources, new_sources, mixed_enc, recording.table_epoch)
    control = _control_for(recording, mixed_enc)
    before_load = model.load_weights_calls
    before_post = model.post_load_calls
    result = apply_stream(
        model, frames, recording, control=control, expected_device="cpu"
    )
    assert model.load_weights_calls == before_load + 1
    assert model.post_load_calls == before_post + 1  # once inside load_weights only
    assert result.post_load_weights_calls == 1
    _assert_states_bitwise_equal(model, _full_reference(new_sources))

    # V4-style pure direct: manual single post_load call.
    model2, old2, recording2 = _record()
    new2 = clone_sources(old2)
    sources_to_dict(new2)["col.weight"][0, 0] += 4.0
    direct_enc = (TensorEncoding.DELTA,) + tuple(
        TensorEncoding.SKIP for _ in MANIFEST_ENTRIES[1:]
    )
    frames2 = _build_frames(old2, new2, direct_enc, recording2.table_epoch)
    control2 = _control_for(recording2, direct_enc)
    before_load2 = model2.load_weights_calls
    before_post2 = model2.post_load_calls
    result2 = apply_stream(
        model2, frames2, recording2, control=control2, expected_device="cpu"
    )
    assert model2.load_weights_calls == before_load2
    assert model2.post_load_calls == before_post2 + 1
    assert result2.post_load_weights_calls == 1
    _assert_states_bitwise_equal(model2, _full_reference(new2))

    # Plain model (no self-call): neither path adds post_load_weights calls.
    plain = FakeSGLangModel(tp_rank=0, tp_size=2)
    plain_recording = record_full_load(
        plain,
        old2,
        manifest=MANIFEST_ENTRIES,
        table_epoch=7,
        static_excluded=STATIC_EXCLUDED,
        expected_device="cpu",
    )
    assert plain_recording.load_calls_post_load is False
    assert plain.post_load_calls == 0
    frames3 = _build_frames(old2, new2, direct_enc, plain_recording.table_epoch)
    control3 = _control_for(plain_recording, direct_enc)
    result3 = apply_stream(
        plain, frames3, plain_recording, control=control3, expected_device="cpu"
    )
    assert plain.post_load_calls == 0
    assert result3.post_load_weights_calls == 0


def test_delta_disabled_full_round_uses_original_path_without_control_or_recording():
    class _NoControlChannel:
        def __init__(self, items):
            self.items = items
            self.control_calls = 0

        def receive_round_control(self, **kwargs):
            self.control_calls += 1
            raise AssertionError("must not receive control when delta disabled")

        def get_iterator(self):
            yield from self.items

    sources = make_fake_sources(0)
    model = FakeSGLangModelV4(tp_rank=0, tp_size=2)
    channel = _NoControlChannel(sources)
    meta = ChannelMeta(
        master_addr="127.0.0.1",
        world_size=1,
        train_world_size=1,
        protocol_version=PROTOCOL_VERSION,
        delta_enabled=False,
        table_epoch=4,
        sync_mode=SyncMode.FULL,
    )
    channel_loader.load_full_round(model, channel, meta)
    assert channel.control_calls == 0
    assert model.load_weights_calls == 1
    assert model.post_load_calls == 1
    assert getattr(model, "_coda_delta_recording", None) is None

def test_audit_host_snapshot_budget_check():
    model, old_sources, _recording = _record()
    required = direct_write.model_state_bytes(model)
    assert required > 0
    with pytest.raises(direct_write.DirectWriteError, match="snapshot"):
        audit_model(
            model,
            lambda target: None,
            max_snapshot_bytes=required - 1,
        )

@pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels.triton_available(),
    reason="Triton CUDA path requires CUDA and triton",
)
def test_gpu_apply_stream_bitmap_delta_matches_cpu_reference(monkeypatch):
    model_cpu, old_sources, recording_cpu = _record()
    new_cpu = clone_sources(old_sources)
    new_map = sources_to_dict(new_cpu)
    new_map["col.weight"][0, 0] += 3.0
    new_map["embed.weight"][3, 1] -= 2.0
    new_map["compressor.wkv"][1, 2] += 7.0
    encodings = (
        TensorEncoding.DELTA,
        TensorEncoding.SKIP,
        TensorEncoding.DELTA,
        TensorEncoding.SKIP,
        TensorEncoding.SKIP,
        TensorEncoding.SKIP,
    )
    frames_cpu = _build_frames(old_sources, new_cpu, encodings, 7)
    control_cpu = _control_for(recording_cpu, encodings)
    apply_stream(
        model_cpu, frames_cpu, recording_cpu, control=control_cpu, expected_device="cpu"
    )

    def never_reference(*a, **kw):
        raise AssertionError("CUDA compact must use the Triton kernel")

    model_gpu = FakeSGLangModelV4(tp_rank=0, tp_size=2).to("cuda")
    sources_gpu = [(name, t.cuda()) for name, t in make_fake_sources(0)]
    recording_gpu = record_full_load(
        model_gpu,
        sources_gpu,
        manifest=MANIFEST_ENTRIES,
        table_epoch=7,
        static_excluded=STATIC_EXCLUDED,
        expected_device="cuda",
    )
    frames_gpu = [(payload.cuda(), meta) for payload, meta in frames_cpu]
    control_gpu = _control_for(recording_gpu, encodings)
    monkeypatch.setattr(kernels, "bitmap_to_indices_reference", never_reference)
    apply_stream(
        model_gpu, frames_gpu, recording_gpu, control=control_gpu, expected_device="cuda"
    )
    assert torch.equal(
        model_gpu.col.weight.cpu(), model_cpu.col.weight
    )
    assert torch.equal(
        model_gpu.embed.weight.cpu(), model_cpu.embed.weight
    )
    assert torch.equal(
        model_gpu.compressor.weight.cpu(), model_cpu.compressor.weight
    )


def test_tiled_delta_unpack_matches_full_order_and_is_bounded():
    mask = torch.zeros(11, dtype=torch.bool)
    mask[[1, 4, 8, 10]] = True
    packed = bitmap.pack_bools(mask)
    expected = torch.tensor([1, 4, 8, 10], dtype=torch.int64)
    for tile_bits in (1, 3, 5, 16):
        indices = direct_write._compact_changed_indices(
            packed, 11, 4, tile_bits=tile_bits
        )
        assert torch.equal(indices, expected)

def test_apply_rejects_short_bit_length_spec_before_any_write():
    model, old_sources, recording = _record()
    before = model.col.weight.detach().clone()
    before_post = model.post_load_calls
    packed = torch.tensor([1], dtype=torch.uint8)  # one bit set, bit_length 8
    value_raw = torch.tensor([123.0], dtype=torch.float32).view(torch.uint8)
    payload = torch.cat([packed, value_raw])
    spec = TensorSpec(
        name="col.weight",
        shape=(4, 4),
        offset=0,
        dtype="torch.float32",
        tensor_id=0,
        encoding=TensorEncoding.DELTA,
        bit_length=8,  # manifest N is 16
        value_count=1,
        bitmap_offset=0,
        value_offset=1,
    )
    meta = MetaFrame(
        is_end=True,
        tensor_specs=[spec],
        payload_numel=payload.numel(),
        protocol_version=3,
        sync_mode=SyncMode.DELTA,
        table_epoch=recording.table_epoch,
        attempt_id=1,
        base_version=0,
        target_version=1,
        bucket_seq=0,
    )
    encodings = (TensorEncoding.DELTA,) + tuple(
        TensorEncoding.SKIP for _ in MANIFEST_ENTRIES[1:]
    )
    control = _control_for(recording, encodings)
    with pytest.raises(ProtocolError, match="bit_length"):
        apply_stream(
            model,
            [(payload, meta)],
            recording,
            control=control,
            expected_device="cpu",
        )
    assert torch.equal(model.col.weight, before)
    assert model.post_load_calls == before_post


def test_full_round_missing_end_frame_does_not_replace_recording(monkeypatch):
    monkeypatch.setattr(channel_loader, "default_expected_device", lambda: torch.device("cpu"))
    old_sources = make_fake_sources(0)
    manifest = list(MANIFEST_ENTRIES)
    digest = manifest_digest(manifest)
    control = RoundControl(
        sync_mode=SyncMode.FULL,
        protocol_version=PROTOCOL_VERSION,
        table_epoch=9,
        attempt_id=1,
        base_version=0,
        target_version=0,
        group_epoch=0,
        manifest=manifest,
        manifest_digest=digest,
    )

    class _Channel:
        def receive_round_control(self, **kwargs):
            return control

        def iter_frames(self, **kwargs):
            # data frame only, no end frame
            yield from _full_frames(old_sources, table_epoch=9, attempt_id=1)[:-1]

    model = FakeSGLangModelV4(tp_rank=0, tp_size=2)
    meta = ChannelMeta(
        master_addr="127.0.0.1",
        world_size=1,
        train_world_size=1,
        protocol_version=PROTOCOL_VERSION,
        delta_enabled=True,
        table_epoch=9,
        attempt_id=1,
        base_version=0,
        target_version=0,
        group_epoch=0,
        sync_mode=SyncMode.FULL,
    )
    with pytest.raises(ProtocolError):
        channel_loader.load_full_round(model, _Channel(), meta)
    assert getattr(model, "_coda_delta_recording", None) is None


def test_normalize_device_resolves_cuda_index(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    assert direct_write.normalize_device("cuda") == torch.device("cuda:3")
    assert direct_write.normalize_device("cuda:1") == torch.device("cuda:1")
    assert channel_loader.default_expected_device() == torch.device("cuda:3")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert channel_loader.default_expected_device() == torch.device("cpu")

class _OpCounter:
    def __init__(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        self.local_scalar = 0
        self.nonzero = 0
        self._base = TorchDispatchMode
        self._mode = self._make_mode()

    def _make_mode(self):
        outer = self
        from torch.utils._python_dispatch import TorchDispatchMode

        class _Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                name = func._schema.name
                if name == "aten::_local_scalar_dense":
                    outer.local_scalar += 1
                elif name == "aten::nonzero":
                    outer.nonzero += 1
                return func(*args, **(kwargs or {}))

        return _Mode()

    def __enter__(self):
        self._mode.__enter__()
        return self

    def __exit__(self, *exc):
        return self._mode.__exit__(*exc)


def test_pack_validation_and_selection_host_reads_constant_across_chunks(monkeypatch):
    import coda.delta_sync.pack as pack_mod

    n = 96
    gen = torch.Generator().manual_seed(21)
    mask = torch.rand(n, generator=gen) < 0.2
    k = int(mask.sum().item())
    packed = bitmap.pack_bools(mask)
    tensor = torch.randn(n, generator=gen, dtype=torch.float32)
    results = []
    for chunk_bytes, tile_bits in ((1, 2), (8, 7), (32, 64)):
        monkeypatch.setattr(bitmap, "_POPCOUNT_CHUNK_BYTES", chunk_bytes)
        monkeypatch.setattr(pack_mod, "_PACK_TILE_BITS", tile_bits)
        with _OpCounter() as counter:
            observed, tail_ok = bitmap.popcount_and_tail_ok(packed, n)
            values = pack_mod._select_changed_values(
                tensor, packed, n, observed
            )
        assert observed == k and tail_ok
        assert torch.equal(values, tensor[mask])
        results.append((counter.local_scalar, counter.nonzero))
    assert len(set(results)) == 1
    assert results[0][1] == 0


def test_apply_delta_host_reads_constant_when_bitmap_tiles_grow(monkeypatch):
    results = []
    for chunk_bytes, tile_bits in ((1, 1), (4, 3), (64, 64)):
        monkeypatch.setattr(bitmap, "_POPCOUNT_CHUNK_BYTES", chunk_bytes)
        monkeypatch.setattr(direct_write, "DELTA_TILE_BITS", tile_bits)
        model, old_sources, recording = _record()
        new_sources = clone_sources(old_sources)
        sources_to_dict(new_sources)["col.weight"][0, 0] += 7.0
        sources_to_dict(new_sources)["col.weight"][3, 1] += 7.0
        encodings = (TensorEncoding.DELTA,) + tuple(
            TensorEncoding.SKIP for _ in MANIFEST_ENTRIES[1:]
        )
        frames = _build_frames(
            old_sources, new_sources, encodings, recording.table_epoch
        )
        control = _control_for(recording, encodings)
        with _OpCounter() as counter:
            apply_stream(
                model,
                frames,
                recording,
                control=control,
                expected_device="cpu",
            )
        results.append((counter.local_scalar, counter.nonzero))
    assert len(set(results)) == 1
    assert results[0][1] == 0


def test_delta_request_table_epoch_mismatch_rejected_without_write_or_version():
    model, old_sources, recording = _record()
    recording.protocol_version = 2
    recording.base_version = 0
    recording.target_version = 0
    recording.group_epoch = 0
    model._coda_delta_recording = recording
    new_sources = clone_sources(old_sources)
    sources_to_dict(new_sources)["col.weight"][0, 0] += 9.0
    encodings = (TensorEncoding.DELTA,) + tuple(
        TensorEncoding.SKIP for _ in MANIFEST_ENTRIES[1:]
    )
    frames = _build_frames(old_sources, new_sources, encodings, recording.table_epoch)
    control = _control_for(recording, encodings, attempt_id=2)
    control.base_version = 0
    control.target_version = 1

    class _Channel:
        def __init__(self):
            self.receive_calls = 0

        def receive_round_control(self, **kwargs):
            self.receive_calls += 1
            return control

        def iter_frames(self, **kwargs):
            yield from frames

    channel = _Channel()
    meta = ChannelMeta(
        master_addr="127.0.0.1",
        world_size=1,
        train_world_size=1,
        protocol_version=3,
        delta_enabled=True,
        table_epoch=recording.table_epoch + 1,  # only request epoch is wrong
        attempt_id=2,
        base_version=0,
        target_version=1,
        group_epoch=0,
        sync_mode=SyncMode.DELTA,
    )
    before_weight = model.col.weight.detach().clone()
    with pytest.raises(ProtocolError, match="table_epoch"):
        channel_loader.load_delta_round(model, channel, meta)
    assert channel.receive_calls == 0
    assert torch.equal(model.col.weight, before_weight)
    assert recording.target_version == 0
    assert recording.base_version == 0


def test_popcount_ranges_host_reads_constant_across_chunks(monkeypatch):
    gen = torch.Generator().manual_seed(31)
    packed = torch.randint(0, 256, (64,), generator=gen, dtype=torch.uint8)
    starts = torch.randint(0, 64 * 8 - 1, (20,), generator=gen, dtype=torch.int64)
    lengths = (torch.rand(20, generator=gen) * (64 * 8 - starts + 1)).long()
    # Force multi-byte middle spans.
    starts[:4] = torch.tensor([0, 12, 37, 100])
    lengths[:4] = torch.tensor([64, 90, 150, 250])
    results = []
    expected = None
    for chunk_bytes in (1, 7, 64):
        monkeypatch.setattr(bitmap, "_POPCOUNT_CHUNK_BYTES", chunk_bytes)
        with _OpCounter() as counter:
            counts = bitmap.popcount_ranges(packed, starts, lengths)
        if expected is None:
            expected = counts
        else:
            assert torch.equal(counts, expected)
        results.append((counter.local_scalar, counter.nonzero))
    assert len(set(results)) == 1


def test_receiver_fixed_write_preserves_raw_bf16_bits_and_skips_all_invalid():
    target_raw = torch.tensor(
        [32705, 32706, 32641, -63, 16256, 0, -32768, 1], dtype=torch.int16
    )
    target = torch.nn.Parameter(target_raw.view(torch.bfloat16).clone())
    values_raw = torch.tensor(
        [-32768, 0, 32705, 32641, -63, 32706, 16256, 1], dtype=torch.int16
    )
    values = values_raw.view(torch.bfloat16)
    flat = target.data.view(-1)
    # All invalid: destination must stay bit-identical.
    before = flat.view(torch.int16).clone()
    count = direct_write._write_fixed_capacity(
        flat,
        torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int64),
        torch.zeros(8, dtype=torch.bool),
        values,
    )
    assert int(count.item()) == 0
    assert torch.equal(flat.view(torch.int16), before)
    # Partial valid with first target position never hit.
    dst = torch.tensor([1, 3, 5, 7, 2, 4, 6, 0], dtype=torch.int64)
    valid = torch.tensor(
        [False, True, False, True, True, False, True, False], dtype=torch.bool
    )
    count = direct_write._write_fixed_capacity(flat, dst, valid, values)
    assert int(count.item()) == 4
    after = flat.view(torch.int16)
    expected = before.clone()
    for position, dest in enumerate(dst.tolist()):
        if bool(valid[position]):
            expected[dest] = values_raw[position]
    assert torch.equal(after, expected)
    # Reversed full mapping covers all slots and preserves every bit pattern.
    count = direct_write._write_fixed_capacity(
        flat,
        torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.int64),
        torch.ones(8, dtype=torch.bool),
        values,
    )
    assert int(count.item()) == 8
    assert torch.equal(
        flat.view(torch.int16),
        values_raw.flip(0),
    )


def test_apply_local_scalar_reads_constant_across_target_count():
    class _ManyTargetsModel(torch.nn.Module):
        def __init__(self, num_targets):
            super().__init__()
            self.num_targets = num_targets
            for index in range(num_targets):
                setattr(
                    self,
                    f"p{index}",
                    torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.float32)),
                )

        def load_weights(self, weights):
            for name, tensor in weights:
                if name != "w":
                    raise KeyError(name)
                with torch.no_grad():
                    for index in range(self.num_targets):
                        getattr(self, f"p{index}").copy_(tensor)

    manifest = [ManifestEntry(0, "w", (4, 4), "torch.float32")]
    mask = torch.zeros(16, dtype=torch.bool)
    mask[0] = True
    bitmap_bytes = bitmap.pack_bools(mask)
    value_bytes = torch.tensor([123.0], dtype=torch.float32).view(torch.uint8)
    payload = torch.cat([bitmap_bytes, value_bytes])
    spec = TensorSpec(
        name="w",
        shape=(4, 4),
        offset=0,
        dtype="torch.float32",
        tensor_id=0,
        encoding=TensorEncoding.DELTA,
        bit_length=16,
        value_count=1,
        bitmap_offset=0,
        value_offset=bitmap_bytes.numel(),
    )
    reads = []
    for num_targets in (1, 4, 16):
        model = _ManyTargetsModel(num_targets)
        source = torch.randn(4, 4, dtype=torch.float32)
        recording = record_full_load(
            model,
            [("w", source)],
            manifest=manifest,
            table_epoch=1,
            expected_device="cpu",
        )
        assert len(recording.targets_by_tensor_id[0]) == num_targets
        meta = MetaFrame(
            is_end=True,
            tensor_specs=[spec],
            payload_numel=payload.numel(),
            protocol_version=3,
            sync_mode=SyncMode.DELTA,
            table_epoch=1,
            attempt_id=1,
            base_version=0,
            target_version=1,
            group_epoch=0,
            bucket_seq=0,
        )
        with _OpCounter() as counter:
            apply_stream(
                model,
                [(payload, meta)],
                recording,
                plan=[TensorEncoding.DELTA],
                expected_device="cpu",
            )
        reads.append(counter.local_scalar)
        assert counter.nonzero == 0
        raw = model.p0.view(-1).view(torch.int32)
        assert int(raw[0].item()) == int(
            torch.tensor([123.0], dtype=torch.float32).view(torch.int32)[0].item()
        )
    assert len(set(reads)) == 1
    assert reads[0] <= 1


def test_on_machine_snapshot_compare_detects_wrong_direct_write():
    model, old_sources, recording = _record()
    new_sources = clone_sources(old_sources)
    new_map = sources_to_dict(new_sources)
    new_map["col.weight"][0, 0] += 17.0
    new_map["embed.weight"][0, 0] += 3.0
    encodings = (
        TensorEncoding.DELTA,
        TensorEncoding.SKIP,
        TensorEncoding.DELTA,
        TensorEncoding.SKIP,
        TensorEncoding.SKIP,
        TensorEncoding.SKIP,
    )
    frames = _build_frames(old_sources, new_sources, encodings, recording.table_epoch)
    control = _control_for(recording, encodings)
    apply_stream(model, frames, recording, control=control, expected_device="cpu")
    reference = _full_reference(new_sources)

    # On-machine helper: snapshot after delta, compare against full replay model bitwise.
    snapshot = snapshot_model_state(model)
    good = compare_model_state_bytes(snapshot, reference)
    assert good.ok is True and good.mismatch is None

    with torch.no_grad():
        model.col.weight[0, 0] += 123.0
    bad_snapshot = snapshot_model_state(model)
    bad = compare_model_state_bytes(bad_snapshot, reference)
    assert bad.ok is False
    assert bad.mismatch is not None
    assert bad.mismatch.name == "col.weight"


def test_delta_index_round_matches_delta_bitmap_apply_bitwise():
    # Same tensor state, one round sent as DELTA bitmap and one as DELTA_INDEX.
    def run(encoding):
        model, old_sources, recording = _record()
        new_sources = clone_sources(old_sources)
        new_map = sources_to_dict(new_sources)
        new_map["col.weight"][0, 0] += 100.0
        new_map["col.weight"][2, 3] += 100.0
        new_map["embed.weight"][0, 0] += 50.0
        encodings = (
            encoding,
            TensorEncoding.SKIP,
            encoding,
            TensorEncoding.FULL,
            TensorEncoding.FULL,
            TensorEncoding.FULL,
        )
        frames = _build_frames(old_sources, new_sources, encodings, recording.table_epoch)
        control = _control_for(recording, encodings)
        apply_stream(model, frames, recording, control=control, expected_device="cpu")
        return _state_bytes(model)

    delta_state = run(TensorEncoding.DELTA)
    index_state = run(TensorEncoding.DELTA_INDEX)
    assert set(delta_state) == set(index_state)
    for name in delta_state:
        assert torch.equal(delta_state[name], index_state[name]), name


def test_delta_index_rejects_out_of_range_unsorted_and_count_mismatch():
    model, old_sources, recording = _record()
    new_sources = clone_sources(old_sources)
    new_map = sources_to_dict(new_sources)
    new_map["col.weight"][0, 0] += 100.0
    new_map["col.weight"][2, 1] += 100.0
    encodings = (
        TensorEncoding.DELTA_INDEX,
        TensorEncoding.SKIP,
        TensorEncoding.SKIP,
        TensorEncoding.FULL,
        TensorEncoding.FULL,
        TensorEncoding.FULL,
    )
    frames = _build_frames(old_sources, new_sources, encodings, recording.table_epoch)
    payload, meta = frames[0]
    spec = [s for s in meta.tensor_specs if s.encoding is TensorEncoding.DELTA_INDEX][0]
    idx_bytes = spec.value_count * 4
    base = spec.bitmap_offset
    control = _control_for(recording, encodings)

    def apply_with_indices(indices, value_count=None):
        bad_payload = payload.clone()
        bad_spec = TensorSpec(
            name=spec.name,
            shape=spec.shape,
            offset=spec.offset,
            dtype=spec.dtype,
            tensor_id=spec.tensor_id,
            encoding=spec.encoding,
            bit_length=spec.bit_length,
            value_count=spec.value_count,
            bitmap_offset=spec.bitmap_offset,
            value_offset=spec.value_offset,
        )
        bad_spec.value_count = value_count if value_count is not None else len(indices)
        if len(indices) * 4 <= idx_bytes:
            bad_payload[base:base + len(indices) * 4] = torch.tensor(
                indices, dtype=torch.int32
            ).view(torch.uint8)
        bad_meta = MetaFrame(
            is_end=meta.is_end,
            tensor_specs=[
                bad_spec if s.tensor_id == spec.tensor_id else s
                for s in meta.tensor_specs
            ],
            payload_numel=meta.payload_numel,
            protocol_version=meta.protocol_version,
            sync_mode=meta.sync_mode,
            table_epoch=meta.table_epoch,
            attempt_id=meta.attempt_id,
            base_version=meta.base_version,
            target_version=meta.target_version,
            bucket_seq=meta.bucket_seq,
        )
        return apply_stream(
            model,
            [(bad_payload, bad_meta)] + frames[1:],
            recording,
            control=control,
            expected_device="cpu",
        )

    good = [int(x) for x in torch.tensor(
        list(payload[base:base + idx_bytes].view(torch.int32))
    ).tolist()]
    assert good == sorted(good)
    with pytest.raises((StreamError, ProtocolError)):
        apply_with_indices([-1, good[1]])
    with pytest.raises((StreamError, ProtocolError)):
        apply_with_indices([good[1], good[0]])
    with pytest.raises((StreamError, ProtocolError)):
        apply_with_indices(good, value_count=len(good) + 1)


class _PackedTupleSplitModel(torch.nn.Module):
    """Mimics SGLang's packed loader: tuple split -> narrow -> copy_."""

    def __init__(self, *, non_view_mul: bool = False):
        super().__init__()
        self.fused = torch.nn.Module()
        self.fused.weight = torch.nn.Parameter(torch.zeros(10, 4))
        self.non_view_mul = non_view_mul

    def load_weights(self, weights):
        for name, tensor in weights:
            if name == "qkv.weight":
                chunks = tensor.split([2, 2, 3], dim=0)
                for start, chunk in zip((0, 2, 4), chunks):
                    if self.non_view_mul:
                        chunk = chunk * 1.0
                    self.fused.weight.data.narrow(0, start, chunk.shape[0]).copy_(chunk)
            elif name == "z.weight":
                self.fused.weight.data.narrow(0, 7, 3).copy_(tensor)


_PACKED_MANIFEST = [
    ManifestEntry(0, "qkv.weight", (7, 4), "torch.float32"),
    ManifestEntry(1, "z.weight", (3, 4), "torch.float32"),
]


def _record_packed(non_view_mul: bool = False):
    model = _PackedTupleSplitModel(non_view_mul=non_view_mul)
    sources = [
        ("qkv.weight", torch.randn(7, 4, generator=torch.Generator().manual_seed(0))),
        ("z.weight", torch.randn(3, 4, generator=torch.Generator().manual_seed(1))),
    ]
    rec = record_full_load(
        model,
        sources,
        manifest=_PACKED_MANIFEST,
        table_epoch=1,
        expected_device="cpu",
    )
    return model, rec


def test_recording_packed_split_with_sizes_is_direct():
    model, rec = _record_packed()
    assert rec.coverage_ok, rec.invalid_reasons
    assert rec.non_direct_names == frozenset()
    by_name = {entry.hf_name: entry.tensor_id for entry in rec.manifest}
    qkv_targets = rec.targets_by_tensor_id[by_name["qkv.weight"]]
    z_targets = rec.targets_by_tensor_id[by_name["z.weight"]]
    assert len(qkv_targets) == 3
    assert len(z_targets) == 1
    assert len(rec.targets_by_param["fused.weight"]) == 4
    assert torch.equal(
        model.fused.weight[7:],
        torch.randn(3, 4, generator=torch.Generator().manual_seed(1)),
    )


def test_recording_split_then_non_view_op_stays_non_direct():
    _, rec = _record_packed(non_view_mul=True)
    assert "qkv.weight" in rec.non_direct_names
    assert "fused.weight" not in rec.targets_by_param
    by_name = {entry.hf_name: entry.tensor_id for entry in rec.manifest}
    assert rec.targets_by_tensor_id.get(by_name["qkv.weight"], ()) == ()
