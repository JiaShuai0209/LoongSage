"""Minimal fake SGLang model for direct-write recording/apply tests.

Covers the loader kinds required by M-B: TP column/row narrow + copy_, vocab
padding fill_(0), torch.cat dependency group (wkv/wgate), copy-then-inplace
rewrite, post_load_weights() derived-cache refresh, and a static parameter not
present in the export manifest.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn

from coda.transfer_mesh.protocol import ManifestEntry

COL_SHAPE = (4, 4)
ROW_SHAPE = (4, 6)
EMBED_VOCAB = 10
EMBED_PADDED = 12
EMBED_HIDDEN = 4
COMPRESSOR_SHAPE = (2, 4)
REWRITE_SHAPE = (4, 3)
STATIC_SHAPE = (3, 5)

MANIFEST_ENTRIES = (
    ManifestEntry(0, "col.weight", COL_SHAPE, "torch.float32"),
    ManifestEntry(1, "row.weight", ROW_SHAPE, "torch.float32"),
    ManifestEntry(2, "embed.weight", (EMBED_VOCAB, EMBED_HIDDEN), "torch.float32"),
    ManifestEntry(3, "compressor.wkv", COMPRESSOR_SHAPE, "torch.float32"),
    ManifestEntry(4, "compressor.wgate", COMPRESSOR_SHAPE, "torch.float32"),
    ManifestEntry(5, "rewrite.weight", REWRITE_SHAPE, "torch.float32"),
)

STATIC_EXCLUDED = ("static.engram",)


class _Holder(nn.Module):
    pass


class FakeSGLangModel(nn.Module):
    """Tiny model whose load_weights performs the listed loader patterns."""

    def __init__(self, tp_rank: int = 0, tp_size: int = 2):
        super().__init__()
        if COL_SHAPE[1] % tp_size != 0 or ROW_SHAPE[0] % tp_size != 0:
            raise ValueError("fake model TP shape must be divisible")
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.col = _Holder()
        self.col.weight = nn.Parameter(
            torch.zeros(
                COL_SHAPE[0], COL_SHAPE[1] // tp_size, dtype=torch.float32
            )
        )
        self.row = _Holder()
        self.row.weight = nn.Parameter(
            torch.zeros(
                ROW_SHAPE[0] // tp_size, ROW_SHAPE[1], dtype=torch.float32
            )
        )
        self.embed = _Holder()
        self.embed.weight = nn.Parameter(
            torch.zeros(EMBED_PADDED, EMBED_HIDDEN, dtype=torch.float32)
        )
        self.compressor = _Holder()
        self.compressor.weight = nn.Parameter(
            torch.zeros(
                COMPRESSOR_SHAPE[0],
                COMPRESSOR_SHAPE[1] * 2,
                dtype=torch.float32,
            )
        )
        self.rewrite = _Holder()
        self.rewrite.weight = nn.Parameter(
            torch.zeros(*REWRITE_SHAPE, dtype=torch.float32)
        )
        self.static = _Holder()
        self.static.engram = nn.Parameter(
            torch.arange(
                1,
                1 + STATIC_SHAPE[0] * STATIC_SHAPE[1],
                dtype=torch.float32,
            ).reshape(*STATIC_SHAPE)
        )
        self.register_buffer(
            "derived_cache",
            torch.zeros(
                COL_SHAPE[0], COL_SHAPE[1] // tp_size, dtype=torch.bfloat16
            ),
        )
        self.load_weights_calls = 0
        self.post_load_calls = 0
        self.loaded_names: list[str] = []

    def post_load_weights(self) -> None:
        self.post_load_calls += 1
        with torch.no_grad():
            self.derived_cache.copy_(self.col.weight.detach().to(torch.bfloat16))

    def load_weights(self, weights) -> None:
        self.load_weights_calls += 1
        col_width = COL_SHAPE[1] // self.tp_size
        row_height = ROW_SHAPE[0] // self.tp_size
        col_start = self.tp_rank * col_width
        row_start = self.tp_rank * row_height
        pending_group: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, tensor in weights:
                self.loaded_names.append(name)
                if name == "col.weight":
                    self.col.weight.copy_(
                        tensor.narrow(1, col_start, col_width)
                    )
                elif name == "row.weight":
                    self.row.weight.copy_(
                        tensor.narrow(0, row_start, row_height)
                    )
                elif name == "embed.weight":
                    valid = min(EMBED_VOCAB, tensor.shape[0])
                    self.embed.weight.narrow(0, 0, valid).copy_(
                        tensor.narrow(0, 0, valid)
                    )
                    self.embed.weight.narrow(
                        0, valid, EMBED_PADDED - valid
                    ).fill_(0.0)
                elif name == "rewrite.weight":
                    self.rewrite.weight.copy_(tensor)
                    self.rewrite.weight.mul_(2.0)
                elif name in ("compressor.wkv", "compressor.wgate"):
                    pending_group[name] = tensor
                    if (
                        "compressor.wkv" in pending_group
                        and "compressor.wgate" in pending_group
                    ):
                        fused = torch.cat(
                            [
                                pending_group["compressor.wkv"],
                                pending_group["compressor.wgate"],
                            ],
                            dim=-1,
                        )
                        self.compressor.weight.copy_(fused)
                        pending_group.clear()
                else:
                    raise KeyError(f"fake model has no loader for {name!r}")
        if pending_group:
            raise RuntimeError(
                f"incomplete dependency group input: {sorted(pending_group)}"
            )


class FakeSGLangModelV4(FakeSGLangModel):
    """V4-style variant whose ``load_weights`` calls ``post_load_weights``."""

    def load_weights(self, weights) -> None:
        super().load_weights(weights)
        self.post_load_weights()


def make_fake_sources(seed: int = 0, dtype: torch.dtype = torch.float32):
    """Version-0 source tensors in manifest order."""
    gen = torch.Generator().manual_seed(seed)
    return [
        (
            entry.hf_name,
            torch.randn(entry.shape, generator=gen, dtype=dtype),
        )
        for entry in MANIFEST_ENTRIES
    ]


def clone_sources(sources):
    return [(name, tensor.clone()) for name, tensor in sources]


def sources_to_dict(sources):
    return OrderedDict((name, tensor) for name, tensor in sources)
