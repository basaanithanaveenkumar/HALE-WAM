"""A transformer block modulated by adaptive LayerNorm (adaLN)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS


@BLOCKS.register_module(name="dit_block")
class DiTBlock(nn.Module):
    """Self-attention and MLP whose shift, scale and residual gate come from a conditioning vector.

    Args:
        hidden_size: token width.
        num_heads: attention heads.
        mlp_ratio: MLP expansion factor.
    """

    input_ports = (
        PortSpec("x", ("B", "N", "D"), "floating"),
        PortSpec("c", ("B", "D"), "floating"),
    )
    output_ports = (PortSpec("tokens", ("B", "N", "D"), "floating"),)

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
        #    Run contiguous QKV linear + SDPA directly over self.attn weights: under torch.func.jvp
        #    on PyTorch 2.x, nn.MultiheadAttention(batch_first=True) transposes to non-contiguous
        #    [N, B, D] before F.linear and triggers a ~2.3 GiB fallback allocation; keeping [B, N, D]
        #    contiguous reduces JVP peak memory by >15x with identical outputs and state_dict keys.
        h = self.norm1(x) * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)  # [B, N, D]
        in_jvp = torch._C._functorch.is_functorch_wrapped_tensor(h)
        b, n, d = h.shape
        head_dim = d // self.attn.num_heads
        qkv = F.linear(h, self.attn.in_proj_weight, self.attn.in_proj_bias)  # [B, N, 3D]
        q, k, v = (
            qkv.view(b, n, 3, self.attn.num_heads, head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )  # 3 x [B, H, N, Dh]
        drop_p = self.attn.dropout if (self.training and not in_jvp) else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)  # [B, H, N, Dh]
        attn_out = self.attn.out_proj(attn_out.transpose(1, 2).reshape(b, n, d))  # [B, N, D]
        x = x + gate_msa.unsqueeze(1) * self.attn_drop(attn_out)  # [B, N, D]
        # 3. Modulated MLP with a gated residual.
        h = self.norm2(x) * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)  # [B, N, D]
        return x + gate_mlp.unsqueeze(1) * self.mlp(h)  # [B, N, D]
