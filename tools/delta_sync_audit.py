#!/usr/bin/env python3
"""On-machine bitwise audit helpers for delta weight sync.

Two subcommands:

* ``selftest-dump`` build a tiny model and dump it (format smoke test).  Real
  dumps come from ``dump_model(model, out_dir)`` called by the import hook
  (``tools/delta_sync_audit_hook/sitecustomize.py``) or directly.
* ``compare`` compare two dumped snapshots (from a delta run and a fresh full
  load of the same version) and report the first mismatching parameter name
  and byte offset.

The comparison itself reuses
``coda.backends.sglang.direct_write.compare_model_state_bytes`` on in-memory
models when available; for files on disk a compact raw format is used:

    <dir>/manifest.json   {name: {"dtype": str, "shape": [...], "bytes": n,
                                  "file": "<safe name>.bin"}}
    <dir>/*.bin           raw little-endian tensor bytes
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import torch

def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def dump_model(model: torch.nn.Module, out_dir: str) -> Dict[str, object]:
    """Dump every parameter and buffer to ``out_dir``; returns the manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, dict] = {}
    items: list[tuple[str, torch.Tensor]] = []
    for name, param in model.named_parameters():
        items.append((name, param.detach()))
    for name, buf in model.named_buffers():
        items.append((f"buffer:{name}", buf.detach()))
    for name, tensor in items:
        raw = tensor.cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        fname = _safe_name(name) + ".bin"
        (out / fname).write_bytes(raw)
        manifest[name] = {
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "bytes": len(raw),
            "file": fname,
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return manifest


def compare_dirs(delta_dir: str, full_dir: str) -> Tuple[bool, Optional[str], int]:
    """Compare two dump directories bytewise; return (ok, mismatch, checked_bytes)."""
    a = json.loads((Path(delta_dir) / "manifest.json").read_text())
    b = json.loads((Path(full_dir) / "manifest.json").read_text())
    if set(a) != set(b):
        only_a = sorted(set(a) - set(b))[:3]
        only_b = sorted(set(b) - set(a))[:3]
        return False, f"name set mismatch: only_delta={only_a} only_full={only_b}", 0
    checked = 0
    for name in sorted(a):
        meta_a, meta_b = a[name], b[name]
        if meta_a["dtype"] != meta_b["dtype"] or meta_a["shape"] != meta_b["shape"]:
            return False, f"{name}: dtype/shape mismatch {meta_a} vs {meta_b}", checked
        raw_a = (Path(delta_dir) / meta_a["file"]).read_bytes()
        raw_b = (Path(full_dir) / meta_b["file"]).read_bytes()
        if len(raw_a) != len(raw_b):
            return False, f"{name}: byte length mismatch {len(raw_a)} vs {len(raw_b)}", checked
        if raw_a != raw_b:
            a = torch.frombuffer(bytearray(raw_a), dtype=torch.uint8)
            b = torch.frombuffer(bytearray(raw_b), dtype=torch.uint8)
            offset = int(torch.nonzero(a != b, as_tuple=False)[0].item())
            return (
                False,
                f"{name}: first mismatch at byte offset {offset} "
                f"(delta=0x{raw_a[offset]:02x} full=0x{raw_b[offset]:02x})",
                checked,
            )
        checked += len(raw_a)
    return True, None, checked


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dump_model = sub.add_parser("selftest-dump", help="synthetic self-test: build a small model, dump it")
    p_dump_model.add_argument("--out", required=True)

    p_cmp = sub.add_parser("compare", help="compare two dump directories")
    p_cmp.add_argument("--delta", required=True)
    p_cmp.add_argument("--full", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "compare":
        ok, mismatch, checked = compare_dirs(args.delta, args.full)
        print(json.dumps({"ok": ok, "mismatch": mismatch, "checked_bytes": checked}))
        return 0 if ok else 1
    if args.cmd == "selftest-dump":
        model = torch.nn.Linear(8, 4, bias=True).to(torch.bfloat16)
        dump_model(model, args.out)
        print(json.dumps({"ok": True, "out": args.out}))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
