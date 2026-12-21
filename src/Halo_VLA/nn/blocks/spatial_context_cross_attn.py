"""JVP-safe bottleneck spatial cross-attention from DiT patches to history + action tokens."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SpatialContextCrossAttention(nn.Module):
    """Cross-attends DiT spatial tokens ``[B, N, D]`` to unpooled context tokens ``[B, L, C]``.

    Runs contiguous ``F.linear`` + ``F.scaled_dot_product_attention`` so forward-mode
    autodiff (``torch.func.jvp``) in MeanFlow works without memory-exploding non-contiguous
    fallbacks. Zero-initialized output projection preserves DiT initialization stability.
    """

    def __init__(
        self,
        hidden_size: int,
        context_dim: int,
        *,
        inner_dim: int = 192,
        num_heads: int = 6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.context_dim = int(context_dim)
        self.inner_dim = int(inner_dim)
        heads = max(1, min(int(num_heads), self.inner_dim))
        while heads > 1 and self.inner_dim % heads != 0:
            heads -= 1
        self.num_heads = heads
        self.head_dim = self.inner_dim // self.num_heads
        self.dropout = float(dropout)

        self.norm_x = nn.LayerNorm(self.hidden_size, eps=1e-6)
        self.norm_ctx = nn.LayerNorm(self.context_dim, eps=1e-6)
        self.q_proj = nn.Linear(self.hidden_size, self.inner_dim, bias=False)
        self.kv_proj = nn.Linear(self.context_dim, 2 * self.inner_dim, bias=False)
        self.out_proj = nn.Linear(self.inner_dim, self.hidden_size, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, context_tokens: torch.Tensor | None) -> torch.Tensor:
        """``x [B, N, D]``, ``context_tokens [B, L, C]`` -> ``[B, N, D]``."""
        if context_tokens is None or context_tokens.numel() == 0:
            return x
        if context_tokens.dim() == 2:
            context_tokens = context_tokens.unsqueeze(1)  # [B, 1, C]

        bsz, n_q, _ = x.shape
        n_k = context_tokens.size(1)
        h_x = self.norm_x(x)  # [B, N, D]
        h_c = self.norm_ctx(context_tokens.to(h_x.dtype))  # [B, L, C]

        q = self.q_proj(h_x).view(bsz, n_q, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, N, Dh]
        kv = self.kv_proj(h_c).view(bsz, n_k, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)  # [2, B, H, L, Dh]
        k, v = kv.unbind(0)  # [B, H, L, Dh] each

        in_jvp = torch._C._functorch.is_functorch_wrapped_tensor(h_x)
        drop_p = self.dropout if (self.training and not in_jvp) else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)  # [B, H, N, Dh]
        merged = attn_out.transpose(1, 2).reshape(bsz, n_q, self.inner_dim)  # [B, N, I]
        return x + self.out_proj(merged)  # [B, N, D]
