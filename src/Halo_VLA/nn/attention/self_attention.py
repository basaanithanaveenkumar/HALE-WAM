"""Single-head self-attention at full width."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class SelfAttn(nn.Module):
    """One attention head as wide as the model, with caller-supplied masks.

    Args:
        emb_dim: token width.
        return_attn_weights: also return the ``[B, S, S]`` weights.
    """

    def __init__(self, emb_dim: int, return_attn_weights: bool = False) -> None:
        super().__init__()
        self.em_dim = emb_dim
        self.query_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.key_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.val_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.scale = 1.0 / math.sqrt(emb_dim)
        self.return_attn_weights = return_attn_weights

    def forward(
        self,
        inputs: torch.Tensor,
        causal_mask: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """``inputs [B, S, D]`` -> ``[B, S, D]``; masks are 1 where attention is allowed."""
        # 1. Project the tokens.
        query = self.query_proj(inputs)  # [B, S, D]
        key = self.key_proj(inputs)  # [B, S, D]
        value = self.val_proj(inputs)  # [B, S, D]
        # 2. Similarity of every query with every key, then the masks.
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale  # [B, S, S]
        if causal_mask is not None:
            scores = scores.masked_fill(causal_mask == 0, float("-inf"))  # [B, S, S]
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask.unsqueeze(1) == 0, float("-inf"))  # [B, S, S]
        # 3. Weights, then the weighted sum of the values.
        weights = F.softmax(scores, dim=-1)  # [B, S, S]
        output = torch.matmul(weights, value)  # [B, S, D]
        if self.return_attn_weights:
            return output, weights
        return output
