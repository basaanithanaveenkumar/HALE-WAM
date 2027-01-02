"""One attention head with its own query, key and value projections."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class HeadAttn(nn.Module):
    """Scaled dot-product attention for a single head.

    :class:`~Navik_VLA.nn.attention.MultiHeadAttn` only borrows this module's three projections
    (so checkpoints keep one entry per head); ``forward`` is the standalone, explicit form.

    Args:
        emb_dim: input width.
        head_size: width of this head.
        drop_fact: dropout on the attention weights.
        causal_mask: let position ``i`` see only positions ``<= i``.
        return_attn_weights: also return the ``[B, S, S]`` weights.
    """

    def __init__(
        self,
        emb_dim: int = 256,
        head_size: int = 16,
        drop_fact: float = 0.0,
        causal_mask: bool = False,
        return_attn_weights: bool = False,
    ) -> None:
        super().__init__()
        self.em_dim = emb_dim
        self.query_proj = nn.Linear(emb_dim, head_size, bias=False)
        self.key_proj = nn.Linear(emb_dim, head_size, bias=False)
        self.val_proj = nn.Linear(emb_dim, head_size, bias=False)
        # Scale by the width of the vectors being dotted (the head), as the fused attention does.
        self.scale = 1.0 / math.sqrt(head_size)
        self.causal_mask = causal_mask
        self.dropout = nn.Dropout(drop_fact)
        self.return_attn_weights = return_attn_weights

    def forward(
        self, inputs: torch.Tensor, pad_mask: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """``inputs [B, S, D]`` -> ``[B, S, H]``; ``pad_mask [B, S]`` is 1 for real tokens."""
        seq_len = inputs.shape[1]
        # 1. Project the tokens.
        query = self.query_proj(inputs)  # [B, S, H]
        key = self.key_proj(inputs)  # [B, S, H]
        value = self.val_proj(inputs)  # [B, S, H]
        # 2. Similarity of every query with every key.
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale  # [B, S, S]
        # 3. Hide the future and the padding.
        if self.causal_mask:
            causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=inputs.device).tril()  # [S, S]
            scores = scores.masked_fill(~causal, float("-inf"))  # [B, S, S]
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask.unsqueeze(1) == 0, float("-inf"))  # [B, S, S]
        # 4. Weights, then the weighted sum of the values.
        weights = self.dropout(F.softmax(scores, dim=-1))  # [B, S, S]
        output = torch.matmul(weights, value)  # [B, S, H]
        if self.return_attn_weights:
            return output, weights
        return output
