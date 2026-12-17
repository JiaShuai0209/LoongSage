"""Tests for ReceiverRules conversion, multi-rank merge and training apply."""

from __future__ import annotations

import pytest
import torch

from coda.delta_sync.contribution import ContributionTableBuilder, direct_regions
from coda.delta_sync.plan import build_plan, groups_from_table
from coda.delta_sync.receiver_rules import (
    ReceiverRules,
    apply_receiver_rules,
    merge_receiver_rules,
)
from coda.delta_sync.types import TensorEncoding
from coda.transfer_mesh.protocol import ProtocolError, manifest_digest
from tests.ut.backends.sglang._fake_sglang_model import (
    MANIFEST_ENTRIES,
    STATIC_EXCLUDED,
    FakeSGLangModel,
    make_fake_sources,
)
from coda.backends.sglang.direct_write import record_full_load


def _manifest_for(entries):
    return tuple(entries)


def test_recording_receiver_rules_maps_names_to_tensor_ids():
    model = FakeSGLangModel(tp_rank=0, tp_size=2)
    rec = record_full_load(
        model,
        make_fake_sources(0),
        manifest=MANIFEST_ENTRIES,
        table_epoch=3,
        static_excluded=STATIC_EXCLUDED,
        expected_device="cpu",
    )
    rules = rec.receiver_rules()
    name_to_id = {e.hf_name: e.tensor_id for e in MANIFEST_ENTRIES}
    expected_non_direct = {
        name_to_id[name] for name in rec.non_direct_names
    }
    assert set(rules.non_direct_tensor_ids) == expected_non_direct
    expected_groups = {
        tuple(sorted(name_to_id[n] for n in group))
        for group in rec.dependency_groups
    }
    assert set(rules.dependency_groups) == expected_groups
    assert rules.manifest_digest == rec.manifest_digest
    restored = ReceiverRules.from_dict(rules.to_dict())
    assert restored == rules


def test_merge_receiver_rules_unions_and_merges_overlapping_groups():
    digest = "abc"
    r1 = ReceiverRules(
        manifest_digest=digest,
        non_direct_tensor_ids=(0,),
        dependency_groups=((0, 1),),
        unconsumed_tensor_ids=(5,),
    )
    r2 = ReceiverRules(
        manifest_digest=digest,
        non_direct_tensor_ids=(2,),
        dependency_groups=((1, 3), (4,)),
        unconsumed_tensor_ids=(4,),
    )
    merged = merge_receiver_rules([r1, r2])
    assert merged.manifest_digest == digest
    assert merged.non_direct_tensor_ids == (0, 2)
    assert merged.unconsumed_tensor_ids == (4, 5)
    assert merged.dependency_groups == ((0, 1, 3), (4,))
    with pytest.raises(ProtocolError):
        merge_receiver_rules([
            r1,
            ReceiverRules(manifest_digest="other"),
        ])


def _builder_with_fake_manifest():
    builder = ContributionTableBuilder()
    cursor = 0
    for entry in MANIFEST_ENTRIES:
        tid = builder.add_tensor(entry.hf_name, entry.shape, torch.float32)
        assert tid == entry.tensor_id
        numel = 1
        for dim in entry.shape:
            numel *= dim
        builder.add_regions(tid, direct_regions(0, cursor, entry.shape))
        cursor += numel
    return builder, cursor


def test_apply_receiver_rules_forces_full_and_creates_dependency_groups():
    digest = manifest_digest(MANIFEST_ENTRIES)
    # Two inference ranks see different non-direct tensors and groups.
    rank_a = ReceiverRules(
        manifest_digest=digest,
        non_direct_tensor_ids=(0,),
        dependency_groups=((0, 3),),
        unconsumed_tensor_ids=(2,),
    )
    rank_b = ReceiverRules(
        manifest_digest=digest,
        non_direct_tensor_ids=(3, 5),
        dependency_groups=((3, 4),),
        unconsumed_tensor_ids=(1,),
    )
    merged = merge_receiver_rules([rank_a, rank_b])
    assert merged.non_direct_tensor_ids == (0, 3, 5)
    assert merged.dependency_groups == ((0, 3, 4),)
    builder, cursor = _builder_with_fake_manifest()
    groups = apply_receiver_rules(builder, merged)
    assert len(groups) == 1
    assert groups[0].member_ids == (0, 3, 4)
    table = builder.build(local_bit_lengths={0: cursor})
    plan = build_plan(
        table,
        [1] * table.tensor_count,
        dense_fallback_byte_ratio=10.0,
        groups=groups_from_table(table),
    )
    non_direct = set(merged.non_direct_tensor_ids)
    for tid in non_direct:
        assert plan.encoding_for(tid) is TensorEncoding.FULL
    for tid in (0, 3, 4):
        assert plan.encoding_for(tid) is TensorEncoding.FULL
    assert all(
        plan.encoding_for(tid) is not TensorEncoding.DELTA or tid not in non_direct
        for tid in range(table.tensor_count)
    )


def test_apply_receiver_rules_rejects_manifest_digest_mismatch():
    builder, _cursor = _builder_with_fake_manifest()
    bad = ReceiverRules(manifest_digest="wrong", non_direct_tensor_ids=(0,))
    with pytest.raises(ProtocolError):
        apply_receiver_rules(builder, bad)
