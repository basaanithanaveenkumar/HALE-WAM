"""World-model conditioning block fusing text embeddings with learnable action tokens."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS


@BLOCKS.register_module(name="world_conditioning_block")
class WorldConditioningBlock(nn.Module):
    """Cross-attends learnable world-action tokens to text embeddings to produce DiT context.

    Args:
        context_dim: Feature dimension of text embeddings and output conditioning vector.
        num_predict_frames: Number of future frames predicted by the world model.
        num_heads: Number of attention heads in the text-action cross-attention block.
        dropout: Dropout probability applied in cross-attention.
    """

    input_ports = (PortSpec("text_emb", ("...", "D"), "floating"),)
    output_ports = (PortSpec("context", ("B", "D"), "floating"),)

    def __init__(
        self,
        context_dim: int,
        num_predict_frames: int = 2,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.world_action_tokens = nn.Parameter(torch.empty(num_predict_frames, context_dim))
        nn.init.normal_(self.world_action_tokens, std=0.02)
        self.text_action_cross_attn = nn.MultiheadAttention(
            context_dim,
            num_heads,
            batch_first=True,
            dropout=dropout,
        )
        self.cfg_null_context = nn.Parameter(torch.zeros(context_dim))

    def forward(self, text_emb: torch.Tensor) -> torch.Tensor:
        """Compute pooled world conditioning vector ``[B, D]`` from ``text_emb [..., D]``."""
        batch = text_emb.size(0)
        if text_emb.dim() == 2:
            kv = text_emb.unsqueeze(1)                                              # [B, 1, D]
        else:
            kv = text_emb.reshape(batch, -1, text_emb.size(-1))                     # [B, L, D]
        queries = self.world_action_tokens.unsqueeze(0).expand(batch, -1, -1)       # [B, F, D]
        queries = queries.to(dtype=kv.dtype)                                        # [B, F, D]
        attended, _ = self.text_action_cross_attn(
            queries,
            kv,
            kv,
            need_weights=False,
        )                                                                           # [B, F, D]
        return attended.mean(dim=1)                                                 # [B, D]
