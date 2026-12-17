"""Receiver rule handshake data shared between inference and training sides.

Full-round recording on each inference rank yields :class:`ReceiverRules`:
tensors that its loader cannot handle with direct affine writes, tensors read
by the same non-copy op (dependency groups), and explicitly unconsumed tensors,
all keyed by final HF ``tensor_id`` plus the manifest digest.  The Controller
transports these rules in M-C; this module provides the serializable data,
multi-rank merge, and the training-side table-builder application.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Sequence

from coda.delta_sync.contribution import ContributionTableBuilder
from coda.delta_sync.plan import DependencyGroup
from coda.delta_sync.types import FullSendReason
from coda.transfer_mesh.protocol import ManifestEntry, ProtocolError, manifest_digest


def receiver_rules_digest(rules: "ReceiverRules | None") -> str:
    """Deterministic digest of merged receiver rules (empty if none)."""
    if rules is None:
        return ""
    import hashlib

    canonical = (
        rules.manifest_digest,
        tuple(rules.non_direct_tensor_ids),
        tuple(tuple(group) for group in rules.dependency_groups),
        tuple(rules.unconsumed_tensor_ids),
    )
    return hashlib.sha256(repr(canonical).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ReceiverRules:
    manifest_digest: str
    non_direct_tensor_ids: tuple[int, ...] = ()
    dependency_groups: tuple[tuple[int, ...], ...] = ()
    unconsumed_tensor_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "non_direct_tensor_ids",
            tuple(sorted({int(i) for i in self.non_direct_tensor_ids})),
        )
        object.__setattr__(
            self,
            "unconsumed_tensor_ids",
            tuple(sorted({int(i) for i in self.unconsumed_tensor_ids})),
        )
        canonical_groups = []
        for group in self.dependency_groups:
            members = tuple(sorted({int(i) for i in group}))
            if members:
                canonical_groups.append(members)
        canonical_groups = tuple(sorted(set(canonical_groups)))
        object.__setattr__(self, "dependency_groups", canonical_groups)

    def to_dict(self) -> dict:
        return {
            "manifest_digest": self.manifest_digest,
            "non_direct_tensor_ids": list(self.non_direct_tensor_ids),
            "dependency_groups": [list(g) for g in self.dependency_groups],
            "unconsumed_tensor_ids": list(self.unconsumed_tensor_ids),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ReceiverRules":
        return cls(
            manifest_digest=str(data["manifest_digest"]),
            non_direct_tensor_ids=tuple(
                int(i) for i in data.get("non_direct_tensor_ids", ())
            ),
            dependency_groups=tuple(
                tuple(int(i) for i in group)
                for group in data.get("dependency_groups", ())
            ),
            unconsumed_tensor_ids=tuple(
                int(i) for i in data.get("unconsumed_tensor_ids", ())
            ),
        )


def merge_receiver_rules(rules_list: Iterable[ReceiverRules]) -> ReceiverRules:
    """Union rules from all inference ranks; merge overlapping groups."""
    rules = list(rules_list)
    if not rules:
        return ReceiverRules(manifest_digest="")
    digests = {r.manifest_digest for r in rules}
    if len(digests) != 1:
        raise ProtocolError(
            f"cannot merge receiver rules with different manifest digests: "
            f"{sorted(digests)}"
        )
    non_direct: set[int] = set()
    unconsumed: set[int] = set()
    groups: list[set[int]] = []
    for item in rules:
        non_direct.update(item.non_direct_tensor_ids)
        unconsumed.update(item.unconsumed_tensor_ids)
        for group in item.dependency_groups:
            member_set = set(group)
            merged = [g for g in groups if g & member_set]
            for g in merged:
                groups.remove(g)
                member_set |= g
            groups.append(member_set)
    canonical_groups = tuple(
        sorted(tuple(sorted(group)) for group in groups)
    )
    return ReceiverRules(
        manifest_digest=next(iter(digests)),
        non_direct_tensor_ids=tuple(sorted(non_direct)),
        dependency_groups=canonical_groups,
        unconsumed_tensor_ids=tuple(sorted(unconsumed)),
    )


def apply_receiver_rules(
    table_builder: ContributionTableBuilder,
    rules: ReceiverRules,
) -> tuple[DependencyGroup, ...]:
    """Apply merged receiver rules to a table builder.

    Non-direct tensors become static FULL (regions cleared), and dependency
    groups are attached to member specs' ``group_ids`` and returned as
    ``DependencyGroup`` objects for ``build_plan``.
    """
    specs = table_builder._specs  # builder-owned list; mutate in place
    entries = [
        ManifestEntry(
            tensor_id=spec.tensor_id,
            hf_name=spec.hf_name,
            shape=tuple(spec.shape),
            dtype=str(spec.dtype),
        )
        for spec in specs
    ]
    if rules.manifest_digest:
        digest = manifest_digest(entries)
        if digest != rules.manifest_digest:
            raise ProtocolError(
                f"receiver rules manifest digest {rules.manifest_digest} != "
                f"builder manifest digest {digest}"
            )
    tensor_count = len(specs)
    for tid in rules.non_direct_tensor_ids:
        if not 0 <= tid < tensor_count:
            raise ValueError(f"non-direct tensor_id {tid} out of range")
    for group in rules.dependency_groups:
        for tid in group:
            if not 0 <= tid < tensor_count:
                raise ValueError(f"dependency group tensor_id {tid} out of range")
    for tid in rules.non_direct_tensor_ids:
        spec = specs[tid]
        if spec.full_send_reason is None:
            specs[tid] = replace(
                spec, full_send_reason=FullSendReason.RECEIVER_NON_DIRECT
            )
        table_builder._regions[tid] = []

    dependency_groups = []
    for index, members in enumerate(rules.dependency_groups):
        group_id = f"receiver:{index}"
        dependency_groups.append(
            DependencyGroup(
                member_ids=tuple(members),
                reload_full=True,
                group_id=group_id,
            )
        )
        for tid in members:
            spec = specs[tid]
            specs[tid] = replace(
                spec,
                group_ids=tuple(dict.fromkeys((*spec.group_ids, group_id))),
            )
    return tuple(dependency_groups)
