"""Shared value types for delta weight synchronization."""

from __future__ import annotations

from enum import Enum, auto


class TensorEncoding(Enum):
    """How one HF output tensor is transmitted in a delta-sync round."""

    SKIP = 0
    DELTA = 1
    FULL = 2
    DELTA_INDEX = 3


def is_delta(encoding: TensorEncoding) -> bool:
    """Whether ``encoding`` carries sparse changed values (bitmap or index list)."""
    return encoding in (TensorEncoding.DELTA, TensorEncoding.DELTA_INDEX)


class FullSendReason(Enum):
    """Why an output tensor is sent in full instead of as a delta."""

    NOT_COUNTABLE = auto()
    UNSUPPORTED_MAPPING = auto()
    PERMUTE_TRANSFORM = auto()
    DTYPE_MISMATCH = auto()
    OVER_BUDGET = auto()
    PERSISTENT_BUFFER = auto()
    OWNER_UNKNOWN = auto()
    EP_ORDER_UNKNOWN = auto()
    VOCAB_TRUNCATION_UNKNOWN = auto()
    COVERAGE_INVALID = auto()
    GROUP_MEMBER_CHANGED = auto()
    DENSE_FALLBACK = auto()
    MANDATORY_RELOAD = auto()
    RECEIVER_NON_DIRECT = auto()
    RANK_FLAGGED = auto()
    ROUND_INVALIDATED = auto()
    TRACKER_UNAVAILABLE = auto()
    DELTA_DISABLED = auto()
    RECEIVER_RULES_CHANGED = auto()
    PERIODIC_RESYNC = auto()
