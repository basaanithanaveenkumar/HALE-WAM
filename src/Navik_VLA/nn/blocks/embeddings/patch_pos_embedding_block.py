"""Vision patch projection and positional embedding block for sequential models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS
from Navik_VLA.nn.layers.embeddings.patch_embedding import PatchEmb


@BLOCKS.register_module(name="patch_pos_embedding_block")
class PatchPosEmbeddingBlock(nn.Module):
    """Projects an image batch into patch tokens with added positional embeddings and dropout.

    Args:
        img_size: Input image side length in pixels.
        p_size: Square patch side length in pixels.
        in_chans: Number of input image channels.
        emb_dim: Output token embedding dimension.
        drop_fact: Dropout probability applied after adding positional embeddings.
        positional_encoding: Optional Section 9.3 positional encoding config mapping.
    """

    input_ports = (PortSpec("x", ("B", "C", "H", "W"), "floating"),)
    output_ports = (PortSpec("tokens", ("B", "P", "D"), "floating"),)

    def __init__(
        self,
        img_size: int = 224,
        p_size: int = 16,
        in_chans: int = 3,
        emb_dim: int = 1024,
        drop_fact: float = 0.0,
        positional_encoding: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.positional_encoding = dict(positional_encoding) if positional_encoding else None
        self.patch_emb = PatchEmb(
            img_size=img_size,
            p_size=p_size,
            in_chans=in_chans,
            emb_dim=emb_dim,
        )
        self.num_pat = self.patch_emb.num_pat
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_pat, emb_dim))
        nn.init.normal_(self.pos_embed, std=0.02)
        self.dropout = nn.Dropout(drop_fact)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convert image tensor ``x [B, C, H, W]`` into patch tokens ``[B, P, D]``."""
        patches = self.patch_emb(x)            # [B, P, D]
        tokens = patches + self.pos_embed      # [B, P, D]
        return self.dropout(tokens)            # [B, P, D]
