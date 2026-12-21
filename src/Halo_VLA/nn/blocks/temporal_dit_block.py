"""JVP-safe factorized 1-D temporal self-attention block across predicted video frames."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class TemporalDiTBlock(nn.Module):
    """Factorized temporal self-attention linking the same spatial patch across future frames.

    Operates on ``[B * F, N, D]`` by reshaping to ``[B * N, F, D]``, adding sinusoidal temporal
    positions, and applying contiguous bottleneck SDPA. Zero-initialized output projection ensures
    clean identity behavior at initialization and falls back cleanly when ``num_frames <= 1``.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        inner_dim: int = 192,
        num_heads: int = 6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.inner_dim = int(inner_dim)
        heads = max(1, min(int(num_heads), self.inner_dim))
        while heads > 1 and self.inner_dim % heads != 0:
            heads -= 1
        self.num_heads = heads
        self.head_dim = self.inner_dim // self.num_heads
        self.dropout = float(dropout)

        self.norm = nn.LayerNorm(self.hidden_size, eps=1e-6)
        self.qkv_proj = nn.Linear(self.hidden_size, 3 * self.inner_dim, bias=False)
        self.out_proj = nn.Linear(self.inner_dim, self.hidden_size, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    @staticmethod
    def _sinusoidal_pos(num_frames: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return sinusoidal temporal positions ``[1, F, D]``."""
        half = max(1, dim // 2)
        freqs = torch.exp(
            -torch.arange(half, dtype=torch.float32, device=device)
            * (math.log(10000.0) / max(half - 1, 1))
        )  # [half]
        pos = torch.arange(num_frames, dtype=torch.float32, device=device).unsqueeze(1) * freqs.unsqueeze(0)  # [F, half]
        emb = torch.cat([torch.sin(pos), torch.cos(pos)], dim=-1)  # [F, 2*half]
        if emb.size(-1) < dim:
            emb = F.pad(emb, (0, dim - emb.size(-1)))
        return emb[:, :dim].unsqueeze(0).to(dtype=dtype)  # [1, F, D]

    def forward(self, x: torch.Tensor, *, num_frames: int = 1) -> torch.Tensor:
        """``x [B * F, N, D]`` -> temporally coupled ``[B * F, N, D]``."""
        if num_frames <= 1 or x.size(0) % num_frames != 0:
            return x
        bf, n_patches, dim = x.shape
        bsz = bf // num_frames

        seq = x.view(bsz, num_frames, n_patches, dim).permute(0, 2, 1, 3).reshape(bsz * n_patches, num_frames, dim)  # [B*N, F, D]
        pos = self._sinusoidal_pos(num_frames, dim, x.device, x.dtype)  # [1, F, D]
        h = self.norm(seq + pos)  # [B*N, F, D]

        qkv = self.qkv_proj(h).view(bsz * n_patches, num_frames, 3, self.num_heads, self.head_dim)  # [B*N, F, 3, H, Dh]
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # 3 x [B*N, H, F, Dh]

        in_jvp = torch._C._functorch.is_functorch_wrapped_tensor(h)
        drop_p = self.dropout if (self.training and not in_jvp) else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)  # [B*N, H, F, Dh]
        merged = attn_out.transpose(1, 2).reshape(bsz * n_patches, num_frames, self.inner_dim)  # [B*N, F, I]
        out_seq = seq + self.out_proj(merged)  # [B*N, F, D]
        return out_seq.view(bsz, n_patches, num_frames, dim).permute(0, 2, 1, 3).reshape(bf, n_patches, dim)  # [B*F, N, D]
