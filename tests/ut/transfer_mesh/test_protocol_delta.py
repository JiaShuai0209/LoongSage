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
    validate_frame_tensor_specs,
    validate_manifest_entries,
)


def test_rank_info_old_pickle_defaults_to_protocol_version_1():
    info = RankInfo.__new__(RankInfo)
    info.__setstate__({"rank": 3, "gpu_id": 1, "ip": "10.0.0.1", "role": None})
    assert info.protocol_version == 1
    assert not supports_delta(info.protocol_version)
    fresh = RankInfo(rank=0, gpu_id=0, ip="127.0.0.1")
    assert fresh.protocol_version == 3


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
        protocol_version=3,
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
    assert restored.protocol_version == 3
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
    assert old_meta.delta_enabled is False
    with pytest.raises(ProtocolVersionError):
        ChannelMeta(
            master_addr="127.0.0.1",
            world_size=2,
            train_world_size=1,
            protocol_version=1,
            delta_enabled=True,
            sync_mode=SyncMode.DELTA,
        )
    with pytest.raises(ProtocolError):
        ChannelMeta(
            master_addr="127.0.0.1",
            world_size=2,
            train_world_size=1,
            protocol_version=3,
            delta_enabled=False,
            sync_mode=SyncMode.DELTA,
        )
    new_meta = ChannelMeta(
        master_addr="127.0.0.1",
        world_size=2,
        train_world_size=1,
        protocol_version=3,
        delta_enabled=True,
        sync_mode=SyncMode.DELTA,
        table_epoch=5,
        attempt_id=9,
        base_version=1,
        target_version=2,
    )
    assert new_meta.protocol_version == 3
    assert new_meta.delta_enabled is True
    assert new_meta.sync_mode is SyncMode.DELTA


def test_round_control_manifest_digest_and_plan_roundtrip():
    entries = [
        ManifestEntry(1, "b.weight", (2, 2), "torch.bfloat16"),
        ManifestEntry(0, "a.weight", (3,), "torch.float32"),
    ]
    digest = manifest_digest(entries)
    assert digest != manifest_digest(list(reversed(entries)))
    changed = [
        ManifestEntry(0, "a.weight", (3,), "torch.float32"),
        ManifestEntry(1, "b.weight", (4, 2), "torch.bfloat16"),
    ]
    assert manifest_digest(changed) != digest
    full = RoundControl(
        sync_mode=SyncMode.FULL,
        protocol_version=3,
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
    assert restored.delta_enabled is True
    delta = RoundControl(
        sync_mode="delta",
        protocol_version=3,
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
    with pytest.raises(ProtocolError):
        RoundControl(
            sync_mode=SyncMode.DELTA, protocol_version=3, delta_enabled=False
        )


def test_validate_frame_meta_rejects_stale_attempt_and_version_mismatch():
    meta = MetaFrame(
        protocol_version=3,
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

def test_validate_manifest_entries_requires_order_ids_unique_names():
    good = [
        ManifestEntry(0, "a", (2,), "torch.float32"),
        ManifestEntry(1, "b", (3,), "torch.bfloat16"),
    ]
    assert validate_manifest_entries(good) == 2
    with pytest.raises(ProtocolError, match="contiguous|order"):
        validate_manifest_entries(
            [good[1], good[0]]
        )
    with pytest.raises(ProtocolError, match="duplicate"):
        validate_manifest_entries(
            [
                ManifestEntry(0, "x", (2,), "torch.float32"),
                ManifestEntry(1, "x", (2,), "torch.float32"),
            ]
        )


def test_validate_frame_tensor_specs_binds_manifest_and_payload_segments():
    entry = ManifestEntry(0, "w", (4, 4), "torch.float32")  # N=16

    def make_spec(**overrides):
        defaults = dict(
            name="w",
            shape=(4, 4),
            offset=0,
            dtype="torch.float32",
            tensor_id=0,
            encoding=TensorEncoding.DELTA,
            bit_length=16,
            value_count=2,
            bitmap_offset=0,
            value_offset=2,
        )
        defaults.update(overrides)
        return TensorSpec(**defaults)

    good = MetaFrame(
        tensor_specs=[make_spec()],
        payload_numel=10,
        protocol_version=3,
        sync_mode=SyncMode.DELTA,
    )
    validate_frame_tensor_specs(good, {0: entry})
    # N=16 but shortened bit_length=8 with matching value_count=1/popcount.
    with pytest.raises(ProtocolError, match="bit_length"):
        validate_frame_tensor_specs(
            MetaFrame(
                tensor_specs=[
                    make_spec(bit_length=8, value_count=1, value_offset=1)
                ],
                payload_numel=5,
                protocol_version=3,
                sync_mode=SyncMode.DELTA,
            ),
            {0: entry},
        )
    with pytest.raises(ProtocolError, match="shape"):
        validate_frame_tensor_specs(
            MetaFrame(
                tensor_specs=[make_spec(shape=(8, 2))],
                payload_numel=10,
                protocol_version=3,
                sync_mode=SyncMode.DELTA,
            ),
            {0: entry},
        )
    with pytest.raises(ProtocolError, match="dtype"):
        validate_frame_tensor_specs(
            MetaFrame(
                tensor_specs=[make_spec(dtype="torch.bfloat16")],
                payload_numel=10,
                protocol_version=3,
                sync_mode=SyncMode.DELTA,
            ),
            {0: entry},
        )
    # Overlapping bitmap/value segments.
    with pytest.raises(ProtocolError, match="overlap|precede"):
        validate_frame_tensor_specs(
            MetaFrame(
                tensor_specs=[make_spec(value_offset=1)],
                payload_numel=9,
                protocol_version=3,
                sync_mode=SyncMode.DELTA,
            ),
            {0: entry},
        )
    # Gap in frame payload.
    with pytest.raises(ProtocolError, match="gap|overlap"):
        validate_frame_tensor_specs(
            MetaFrame(
                tensor_specs=[make_spec(value_offset=3)],
                payload_numel=11,
                protocol_version=3,
                sync_mode=SyncMode.DELTA,
            ),
            {0: entry},
        )
    # Negative offset / out-of-bounds.
    with pytest.raises(ProtocolError):
        validate_frame_tensor_specs(
            MetaFrame(
                tensor_specs=[make_spec(bitmap_offset=-1)],
                payload_numel=10,
                protocol_version=3,
                sync_mode=SyncMode.DELTA,
            ),
            {0: entry},
        )
    # FULL shape/count bound.
    with pytest.raises(ProtocolError, match="value_count"):
        validate_frame_tensor_specs(
            MetaFrame(
                tensor_specs=[
                    make_spec(
                        encoding=TensorEncoding.FULL,
                        value_count=4,
                        value_offset=0,
                    )
                ],
                payload_numel=64,
                protocol_version=3,
                sync_mode=SyncMode.FULL,
            ),
            {0: entry},
        )


def test_round_identity_fields_mismatch_keep_exception_types_and_order():
    from dataclasses import replace

    from coda.transfer_mesh.protocol import (
        CONTROL_IDENTITY_ORDER,
        FRAME_IDENTITY_ORDER,
        RoundIdentity,
        validate_round_identity,
    )

    expected = RoundIdentity(
        attempt_id=5,
        table_epoch=7,
        base_version=2,
        target_version=3,
        group_epoch=1,
        sync_mode=SyncMode.DELTA,
        protocol_version=3,
        manifest_digest="digest",
    )
    mismatches = {
        "attempt_id": (4, StaleAttemptError),
        "table_epoch": (8, ProtocolError),
        "base_version": (9, ProtocolError),
        "target_version": (9, ProtocolError),
        "group_epoch": (9, ProtocolError),
        "sync_mode": (SyncMode.FULL, ProtocolError),
        "protocol_version": (1, ProtocolError),
        "manifest_digest": ("other", ProtocolError),
    }
    for field, (bad, exc_type) in mismatches.items():
        actual = replace(expected, **{field: bad})
        orders = (
            (CONTROL_IDENTITY_ORDER,)
            if field == "manifest_digest"
            else (FRAME_IDENTITY_ORDER, CONTROL_IDENTITY_ORDER)
        )
        for order in orders:
            with pytest.raises(exc_type):
                validate_round_identity(actual, expected, order=order)

    # Field iteration order is preserved per layer.
    both_wrong = replace(expected, attempt_id=4, table_epoch=99)
    with pytest.raises(StaleAttemptError):
        validate_round_identity(
            both_wrong, expected, context="frame", order=FRAME_IDENTITY_ORDER
        )
    with pytest.raises(ProtocolError, match="table_epoch"):
        validate_round_identity(
            both_wrong, expected, context="control", order=CONTROL_IDENTITY_ORDER
        )


def test_validate_frame_meta_wrapper_matches_identity_checks():
    from coda.transfer_mesh.protocol import RoundIdentity, validate_frame_meta

    frame = MetaFrame(
        is_end=True,
        protocol_version=3,
        sync_mode=SyncMode.DELTA,
        table_epoch=7,
        attempt_id=5,
        base_version=2,
        target_version=3,
        group_epoch=1,
    )
    validate_frame_meta(
        frame,
        expected_attempt_id=5,
        expected_table_epoch=7,
        expected_sync_mode=SyncMode.DELTA,
        expected_protocol_version=3,
        expected_base_version=2,
        expected_target_version=3,
        expected_group_epoch=1,
    )
    cases = [
        ({"expected_attempt_id": 4}, StaleAttemptError),
        ({"expected_table_epoch": 8}, ProtocolError),
        ({"expected_sync_mode": SyncMode.FULL}, ProtocolError),
        ({"expected_protocol_version": 1}, ProtocolError),
        ({"expected_base_version": 9}, ProtocolError),
        ({"expected_target_version": 9}, ProtocolError),
        ({"expected_group_epoch": 9}, ProtocolError),
    ]
    for kwargs, exc_type in cases:
        with pytest.raises(exc_type):
            validate_frame_meta(frame, **kwargs)
    assert RoundIdentity.from_frame(frame).attempt_id == 5


def test_protocol_v3_plan_values_and_mixed_version_rejection(monkeypatch):
    import coda.transfer_mesh.channel as channel_mod
    from coda.transfer_mesh.topology import Role

    entries = [ManifestEntry(0, "w", (4,), "torch.float32")]
    digest = manifest_digest(entries)
    # Plan value 3 (DELTA_INDEX) is accepted on v3; 4 is rejected.
    ok = RoundControl(
        sync_mode=SyncMode.DELTA,
        protocol_version=3,
        table_epoch=0,
        attempt_id=0,
        base_version=0,
        target_version=1,
        manifest_digest=digest,
        plan=bytes([3]),
        tensor_count=1,
    )
    assert ok.plan_encodings() == (TensorEncoding.DELTA_INDEX,)
    with pytest.raises(ProtocolError, match="invalid plan encoding"):
        RoundControl(
            sync_mode=SyncMode.DELTA,
            protocol_version=3,
            table_epoch=0,
            attempt_id=0,
            base_version=0,
            target_version=1,
            manifest_digest=digest,
            plan=bytes([4]),
            tensor_count=1,
        )
    # v2 peer is rejected by supports_delta and at channel init handshake.
    with pytest.raises(ProtocolVersionError):
        RoundControl(
            sync_mode=SyncMode.DELTA,
            protocol_version=2,
            manifest_digest=digest,
            plan=bytes([1]),
        )
    import coda.transfer_mesh.channel as channel_mod
    from coda.transfer_mesh.topology import Role
    ch = channel_mod.TransferMeshChannel(
        master_addr="127.0.0.1",
        addr="127.0.0.1",
        gpu_id=0,
        world_size=2,
        rank=0,
        role=Role.SENDER,
        src_rank=0,
        buffer_size_bytes=16,
        device="cpu",
        reuse_buffer=True,
    )
    ch._create_pg = lambda *args, **kwargs: object()

    def fake_gather(out, my_info, group=None):
        out[:] = [
            RankInfo(rank=0, gpu_id=0, ip="127.0.0.1", role=Role.SENDER, protocol_version=2),
            RankInfo(rank=1, gpu_id=1, ip="127.0.0.1", role=Role.RECEIVER, protocol_version=3),
        ]

    monkeypatch.setattr(channel_mod.dist, "all_gather_object", fake_gather)
    with pytest.raises(ProtocolVersionError, match="protocol versions"):
        ch.init_groups()
