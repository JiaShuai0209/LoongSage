"""Protocol-level tests for delta-sync fields, compatibility and control frames."""

from __future__ import annotations

import pickle

import pytest
import torch

from coda.delta_sync.types import TensorEncoding
from coda.transfer_mesh import (
    ChannelMeta,
    ManifestEntry,
    MetaFrame,
    ProtocolError,
    ProtocolVersionError,
    RankInfo,
    RoundControl,
    StaleAttemptError,
    SyncMode,
    TensorSpec,
    manifest_digest,
    supports_delta,
    validate_frame_meta,
)


def test_rank_info_old_pickle_defaults_to_protocol_version_1():
    info = RankInfo.__new__(RankInfo)
    info.__setstate__({"rank": 3, "gpu_id": 1, "ip": "10.0.0.1", "role": None})
    assert info.protocol_version == 1
    assert not supports_delta(info.protocol_version)
    fresh = RankInfo(rank=0, gpu_id=0, ip="127.0.0.1")
    assert fresh.protocol_version == 2


def test_meta_frame_and_tensor_spec_old_state_defaults():
    frame = MetaFrame.__new__(MetaFrame)
    frame.__setstate__(
        {"is_end": False, "tensor_specs": [], "payload_numel": 0}
    )
    assert frame.protocol_version == 1
    assert frame.sync_mode is SyncMode.FULL
    assert frame.table_epoch == 0
    spec = TensorSpec.__new__(TensorSpec)
    spec.__setstate__({"name": "w", "shape": (2, 3), "offset": 0, "dtype": "torch.float32"})
    assert spec.encoding is TensorEncoding.FULL
    assert spec.tensor_id is None
    assert spec.bit_length == 6
    assert spec.value_count == 6
    assert spec.bitmap_offset == 0
    assert spec.value_offset == 0


def test_tensor_spec_and_meta_frame_new_fields_roundtrip():
    spec = TensorSpec(
        name="w",
        shape=(4,),
        offset=8,
        dtype="torch.bfloat16",
        tensor_id=5,
        encoding=TensorEncoding.DELTA,
        bit_length=4,
        value_count=2,
        bitmap_offset=8,
        value_offset=9,
    )
    frame = MetaFrame(
        is_end=True,
        tensor_specs=[spec],
        payload_numel=12,
        protocol_version=2,
        sync_mode=SyncMode.DELTA,
        table_epoch=3,
        attempt_id=7,
        base_version=10,
        target_version=11,
        group_epoch=2,
        bucket_seq=4,
    )
    restored = MetaFrame.deserialize(frame.serialize())
    assert restored.is_end is True
    assert restored.protocol_version == 2
    assert restored.sync_mode is SyncMode.DELTA
    assert restored.table_epoch == 3
    assert restored.attempt_id == 7
    assert restored.base_version == 10
    assert restored.target_version == 11
    assert restored.group_epoch == 2
    assert restored.bucket_seq == 4
    assert restored.tensor_specs[0] == spec


def test_channel_meta_old_dict_defaults_to_version_1_and_delta_requires_v2():
    old_meta = ChannelMeta(
        master_addr="127.0.0.1", world_size=2, train_world_size=1
    )
    assert old_meta.protocol_version == 1
    assert old_meta.sync_mode is SyncMode.FULL
    assert old_meta.table_epoch == 0
    with pytest.raises(ProtocolVersionError):
        ChannelMeta(
            master_addr="127.0.0.1",
            world_size=2,
            train_world_size=1,
            protocol_version=1,
            sync_mode=SyncMode.DELTA,
        )
    new_meta = ChannelMeta(
        master_addr="127.0.0.1",
        world_size=2,
        train_world_size=1,
        protocol_version=2,
        sync_mode=SyncMode.DELTA,
        table_epoch=5,
        attempt_id=9,
        base_version=1,
        target_version=2,
    )
    assert new_meta.protocol_version == 2
    assert new_meta.sync_mode is SyncMode.DELTA


def test_round_control_manifest_digest_and_plan_roundtrip():
    entries = [
        ManifestEntry(1, "b.weight", (2, 2), "torch.bfloat16"),
        ManifestEntry(0, "a.weight", (3,), "torch.float32"),
    ]
    digest = manifest_digest(entries)
    assert digest == manifest_digest(list(reversed(entries)))
    changed = [
        ManifestEntry(0, "a.weight", (3,), "torch.float32"),
        ManifestEntry(1, "b.weight", (4, 2), "torch.bfloat16"),
    ]
    assert manifest_digest(changed) != digest
    full = RoundControl(
        sync_mode=SyncMode.FULL,
        protocol_version=2,
        table_epoch=1,
        attempt_id=2,
        base_version=0,
        target_version=3,
        manifest=entries,
        manifest_digest=digest,
    )
    restored = RoundControl.deserialize(full.serialize())
    assert restored.manifest == full.manifest
    assert restored.manifest_digest == digest
    delta = RoundControl(
        sync_mode="delta",
        protocol_version=2,
        table_epoch=1,
        attempt_id=2,
        base_version=3,
        target_version=4,
        manifest_digest=digest,
        plan=bytes([0, 1, 2]),
        tensor_count=3,
    )
    assert delta.sync_mode is SyncMode.DELTA
    assert delta.plan_encodings() == (
        TensorEncoding.SKIP,
        TensorEncoding.DELTA,
        TensorEncoding.FULL,
    )
    assert RoundControl.deserialize(delta.serialize()).plan == bytes([0, 1, 2])
    with pytest.raises(ProtocolVersionError):
        RoundControl(sync_mode=SyncMode.DELTA, protocol_version=1)


def test_validate_frame_meta_rejects_stale_attempt_and_version_mismatch():
    meta = MetaFrame(
        protocol_version=2,
        sync_mode=SyncMode.DELTA,
        attempt_id=4,
        table_epoch=2,
    )
    validate_frame_meta(
        meta, expected_attempt_id=4, expected_table_epoch=2,
        expected_sync_mode=SyncMode.DELTA,
    )
    with pytest.raises(StaleAttemptError):
        validate_frame_meta(meta, expected_attempt_id=3)
    with pytest.raises(ProtocolError):
        validate_frame_meta(meta, expected_table_epoch=9)
    old_delta = MetaFrame(protocol_version=1, sync_mode=SyncMode.FULL)
    old_delta.__dict__["sync_mode"] = SyncMode.DELTA
    with pytest.raises(ProtocolVersionError):
        validate_frame_meta(old_delta)
    with pytest.raises(ProtocolError):
        validate_frame_meta(
            MetaFrame(protocol_version=1, sync_mode=SyncMode.FULL),
            expected_sync_mode=SyncMode.DELTA,
        )
