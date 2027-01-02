"""The flow source ``z0``: one latent built from the image, the instruction and the robot state."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.core.exceptions import ModelInputError
from Navik_VLA.nn.blocks.vita.source_block import SourceBlock
from Navik_VLA.nn.layers.vita.qk_norm_attention import QKNormAttention


class SourceQFormer(nn.Module):
    """Learned queries fused over several :class:`SourceBlock` layers and pooled by a readout query.

    Mirrors the released ``VideoKVQueryLatentActionSource``: the visual memory is the keys and
    values of the video transformer's last layer for the current frame.

    The state passes through ``LayerNorm``, as released, which removes its mean and scale (all but
    the ordering of a 2-value state). Exact values must reach the model through the video memory.

    Args:
        video_dim: width of the video keys and values.
        text_dim: width of the instruction tokens.
        proprio_dim: robot state size.
        latent_dim: size of ``z0`` (equal to the action latent).
        width: query width; ``num_heads * head_dim`` must equal it.
        num_queries: learned queries.
        num_layers: Q-Former layers.
        num_heads: attention heads.
        ffn_dim: feed-forward hidden width.
    """

    def __init__(
        self,
        video_dim: int,
        text_dim: int,
        proprio_dim: int,
        latent_dim: int,
        width: int = 512,
        num_queries: int = 16,
        num_layers: int = 4,
        num_heads: int = 8,
        ffn_dim: int = 2048,
    ) -> None:
        super().__init__()
        if width % num_heads:
            raise ModelInputError(f"width {width} must be divisible by num_heads {num_heads}")
        head_dim = width // num_heads
        self.video_key_adapter = nn.Linear(video_dim, width)
        self.video_value_adapter = nn.Linear(video_dim, width)
        self.text_projection = nn.Sequential(
            nn.LayerNorm(text_dim), nn.Linear(text_dim, width), nn.SiLU()
        )
        self.proprio_projection = nn.Sequential(
            nn.LayerNorm(proprio_dim), nn.Linear(proprio_dim, width), nn.SiLU()
        )
        self.language_type = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.proprio_type = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, num_queries, width) * 0.02)
        self.blocks = nn.ModuleList(
            SourceBlock(width, num_heads, head_dim, ffn_dim) for _ in range(num_layers)
        )
        self.readout_query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.readout_query_norm = nn.LayerNorm(width)
        self.readout_memory_norm = nn.LayerNorm(width)
        self.readout_attention = QKNormAttention(width, num_heads, head_dim)
        self.output_norm = nn.LayerNorm(width)
        self.output_projection = nn.Linear(width, latent_dim)

    def forward(
        self,
        video_keys: torch.Tensor,
        video_values: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        proprio: torch.Tensor,
    ) -> torch.Tensor:
        """``video_* [B, P, V]``, ``text_tokens [B, L, T]``, ``text_mask [B, L]``, ``proprio [B, S]`` -> ``z0 [B, Z]``."""
        batch = proprio.shape[0]
        # 1. Instruction tokens and one state token form the semantic memory.
        words = self.text_projection(text_tokens) + self.language_type  # [B, L, D]
        state = self.proprio_projection(proprio).unsqueeze(1) + self.proprio_type  # [B, 1, D]
        semantic = torch.cat([words, state], dim=1)  # [B, L+1, D]
        semantic_mask = torch.cat(
            [text_mask.bool(), text_mask.new_ones(batch, 1).bool()], dim=1
        )  # [B, L+1]
        # 2. Separate adapters bring the video keys and values to the query width.
        keys = self.video_key_adapter(video_keys)  # [B, P, D]
        values = self.video_value_adapter(video_values)  # [B, P, D]
        # 3. The queries pass through the layers.
        queries = self.queries.expand(batch, -1, -1)  # [B, M, D]
        for block in self.blocks:
            queries = block(queries, semantic, semantic_mask, keys, values)  # [B, M, D]
        # 4. One more query reads all of them and becomes the source latent.
        readout = self.readout_query.expand(batch, -1, -1)  # [B, 1, D]
        readout = readout + self.readout_attention(
            self.readout_query_norm(readout), self.readout_memory_norm(queries)
        )  # [B, 1, D]
        return self.output_projection(self.output_norm(readout))[:, 0]  # [B, Z]
