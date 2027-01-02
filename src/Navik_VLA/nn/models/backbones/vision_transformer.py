"""The built-in Vision Transformer encoder."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import MODELS
from Navik_VLA.nn.blocks import TransformerBlock
from Navik_VLA.nn.layers.embeddings.patch_embedding import PatchEmb


@MODELS.register_module(name="vis_transformer")
class VisTransformer(nn.Module):
    """``image -> patch tokens + positions -> [block] x num_layers -> LayerNorm``.

    Args:
        img_size: input side length.
        p_size: patch side length.
        in_chans: image channels.
        emb_dim: token width.
        num_layers: number of blocks.
        num_heads: attention heads.
        mlp_dim: feed-forward hidden width.
        drop_fact: dropout.
    """

    input_ports = (PortSpec("x", ("B", "C", "H", "W"), "floating"),)
    output_ports = (PortSpec("tokens", ("B", "P", "D"), "floating"),)

    def __init__(
        self,
        img_size: int = 224,
        p_size: int = 16,
        in_chans: int = 3,
        emb_dim: int = 1024,
        num_layers: int = 6,
        num_heads: int = 8,
        mlp_dim: int = 2048,
        drop_fact: float = 0.0,
    ) -> None:
        super().__init__()
        self.patch_emb = PatchEmb(img_size=img_size, p_size=p_size, in_chans=in_chans, emb_dim=emb_dim)
        self.num_pat = self.patch_emb.num_pat
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_pat, emb_dim))
        nn.init.normal_(self.pos_embed, std=0.02)
        self.dropout = nn.Dropout(drop_fact)
        self.lay_norm = nn.LayerNorm(emb_dim)
        self.transformer = nn.ModuleList(
            [
                TransformerBlock(
                    emb_dim=emb_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    drop_fact=drop_fact,
                    causal_mask=False,
                    use_moe=False,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x [B, C, H, W]`` -> patch features ``[B, P, D]``."""
        # 1. Patch tokens plus learned positions.
        tokens = self.dropout(self.patch_emb(x) + self.pos_embed)  # [B, P, D]
        # 2. The blocks, each keeping the shape.
        for block in self.transformer:
            tokens = block(tokens)  # [B, P, D]
        # 3. The final norm.
        return self.lay_norm(tokens)  # [B, P, D]
