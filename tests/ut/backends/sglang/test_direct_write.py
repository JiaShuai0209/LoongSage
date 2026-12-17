"""Receiver-side recording/direct-write tests with the fake SGLang model."""

from __future__ import annotations

import pytest
import torch

from coda.backends.sglang import channel_loader
from coda.backends.sglang.direct_write import (
    ApplyResult,
    LayoutError,
    ProtocolError,
    StreamError,
    apply_stream,
    audit_model,
    record_full_load,
    should_run_audit,
)
from coda.delta_sync import bitmap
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
    EMBED_PADDED,
    EMBED_VOCAB,
    MANIFEST_ENTRIES,
    STATIC_EXCLUDED,
    FakeSGLangModel,
    clone_sources,
    make_fake_sources,
    sources_to_dict,
)


def _record(model=None, seed=0):
    model = model or FakeSGLangModel(tp_rank=0, tp_size=2)
    sources = make_fake_sources(seed)
    recording = record_full_load(
        model,
        sources,
        manifest=MANIFEST_ENTRIES,
        table_epoch=7,
        static_excluded=STATIC_EXCLUDED,
        expected_device="cpu",
    )
    model.post_load_weights()
    return model, sources, recording


def _encode_frame(specs_and_payloads, *, table_epoch, attempt_id=1, is_end=False):
    payload_parts = []
    specs = []
    cursor = 0
    for name, shape, dtype, encoding, kind, bitmap_packed, values in specs_and_payloads:
        if kind == "delta":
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
                    encoding=TensorEncoding.DELTA,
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
        if encoding is TensorEncoding.DELTA:
            old_bits = old.reshape(-1).view(torch.int32)
            new_bits = new.reshape(-1).view(torch.int32)
            changed = old_bits != new_bits
            packed = bitmap.pack_bools(changed)
            values = new.reshape(-1)[changed]
            pieces.append(
                (
                    entry.hf_name,
                    entry.shape,
                    new.dtype,
                    encoding,
                    "delta",
                    packed,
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
    model = FakeSGLangModel(tp_rank=tp_rank, tp_size=tp_size)
    model.load_weights(new_sources)
    model.post_load_weights()
    return model


def test_full_recording_then_delta_apply_matches_full_reload_bitwise():
    model, old_sources, recording = _record()
    assert recording.coverage_ok, recording.invalid_reasons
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
        target.post_load_weights()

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


def test_channel_loader_full_recording_then_delta_round():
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

        def receive_round_control(self, **kwargs):
            return self.control

        def get_iterator(self):
            yield from self.full_items

        def iter_frames(self, **kwargs):
            yield from self.frames

    model = FakeSGLangModel(tp_rank=0, tp_size=2)
    full_control = RoundControl(
        sync_mode=SyncMode.FULL,
        protocol_version=PROTOCOL_VERSION,
        table_epoch=9,
        attempt_id=1,
        base_version=0,
        target_version=0,
        manifest=manifest,
        manifest_digest=digest,
    )
    full_meta = ChannelMeta(
        master_addr="127.0.0.1",
        world_size=1,
        train_world_size=1,
        protocol_version=PROTOCOL_VERSION,
        table_epoch=9,
        sync_mode=SyncMode.FULL,
    )
    channel_loader.load_full_round(
        model, _FakeChannel(full_control, old_sources), full_meta
    )
    recording = getattr(model, "_coda_delta_recording", None)
    assert recording is not None
    assert recording.coverage_ok, recording.invalid_reasons
    model.post_load_weights()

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
        table_epoch=9,
        attempt_id=2,
        sync_mode=SyncMode.DELTA,
    )
    before_post = model.post_load_calls
    result = channel_loader.load_delta_round(
        model, _FakeChannel(delta_control, frames=frames), delta_meta
    )
    assert result.post_load_weights_called is True
    assert model.post_load_calls == before_post + 1
    reference = _full_reference(new_sources)
    _assert_states_bitwise_equal(model, reference)

def test_audit_frequency_helper():
    assert should_run_audit(2, 4)
    assert should_run_audit(1, 0)
    assert not should_run_audit(2, 3)
    assert not should_run_audit(0, 0)

