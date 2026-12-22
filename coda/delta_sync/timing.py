"""Optional precise timing switches for weight-sync measurements.

Default mode attributes host time to mutually exclusive segments (export,
encode, transfer wait / recv wait, delta, raw tensor).  Because CUDA work is
asynchronous, GPU work is attributed to the next blocking point, which can
put export/apply GPU time into wait.  Setting ``WEIGHT_SYNC_PRECISE_TIMING=1``
inserts ``torch.cuda.synchronize()`` at segment boundaries so each segment
reflects its own real GPU cost at the price of losing host/GPU overlap.
"""

from __future__ import annotations

import os

import torch


def precise_timing_enabled() -> bool:
    return os.environ.get("WEIGHT_SYNC_PRECISE_TIMING", "") == "1"


def maybe_synchronize() -> None:
    """Synchronize the current CUDA device when precise timing is enabled."""
    if precise_timing_enabled() and torch.cuda.is_available():
        torch.cuda.synchronize()
