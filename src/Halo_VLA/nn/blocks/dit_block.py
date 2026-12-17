"""A transformer block modulated by adaptive LayerNorm (adaLN)."""

from __future__ import annotations

import torch
from torch import nn


class DiTBlock(nn.Module):
    """Self-attention and MLP whose shift, scale and residual gate come from a conditioning vector.

    Args:
        hidden_size: token width.
        num_heads: attention heads.
        mlp_ratio: MLP expansion factor.
    """

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_size),
            nn.Dropout(dropout),
        )
        # Six modulation vectors: shift, scale and gate for the attention and for the MLP.
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """``x [B, N, D]``, conditioning ``c [B, D]`` -> ``[B, N, D]``."""
        # 1. The six modulation vectors.
        modulation = self.adaLN_modulation(c)  # [B, 6D]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.chunk(6, dim=1)  # 6 x [B, D]
        # 2. Modulated self-attention with a gated residual.
        #    Fused SDPA (need_weights=False) avoids storing attention matrices during normal
        #    training, but lacks forward-mode AD (jvp) on CPU/MPS; fall back to math attention
        #    when wrapped by torch.func.jvp (which runs under no_grad anyway).
        h = self.norm1(x) * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)  # [B, N, D]
        in_jvp = torch._C._functorch.is_functorch_wrapped_tensor(h)
        x = x + gate_msa.unsqueeze(1) * self.attn_drop(self.attn(h, h, h, need_weights=in_jvp)[0])  # [B, N, D]
        # 3. Modulated MLP with a gated residual.
        h = self.norm2(x) * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)  # [B, N, D]
        return x + gate_mlp.unsqueeze(1) * self.mlp(h)  # [B, N, D]
