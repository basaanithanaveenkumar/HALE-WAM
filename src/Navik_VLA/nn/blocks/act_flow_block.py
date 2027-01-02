"""Action Chunking Transformer block with AdaLN-Zero flow conditioning and observation cross-attention."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS


@BLOCKS.register_module(name="act_flow_block")
class ACTFlowBlock(nn.Module):
    """Bidirectional chunk self-attention, observation cross-attention, and MLP with AdaLN-Zero.

    Args:
        hidden_dim: transformer token width.
        num_heads: attention heads dividing ``hidden_dim``.
        mlp_ratio: feed-forward expansion factor.
        dropout: attention and feed-forward dropout rate.
    """

    input_ports = (
        PortSpec("x", ("B", "C", "D"), "floating"),
        PortSpec("memory", ("B", "M", "D"), "floating"),
        PortSpec("cond", ("B", "D"), "floating"),
    )
    output_ports = (PortSpec("tokens", ("B", "C", "D"), "floating"),)

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_cross_q = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.norm_cross_kv = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_dim),
            nn.Dropout(dropout),
        )
        # Six AdaLN-Zero modulation signals for self-attention over the chunk and the MLP.
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim, bias=True))
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """``x [B, chunk, D]``, ``memory [B, M, D]``, ``cond [B, D]`` -> ``[B, chunk, D]``."""
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(cond).chunk(6, dim=1)  # 6 x [B, D]
        )
        # 1. Bidirectional self-attention across all future steps in the action chunk.
        h = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)  # [B, chunk, D]
        x = x + gate_msa.unsqueeze(1) * self.self_attn(h, h, h, need_weights=False)[0]  # [B, chunk, D]
        # 2. Cross-attention into the VLM observation & proprioception context.
        q = self.norm_cross_q(x)  # [B, chunk, D]
        kv = self.norm_cross_kv(memory)  # [B, M, D]
        x = x + self.cross_attn(q, kv, kv, need_weights=False)[0]  # [B, chunk, D]
        # 3. Modulated point-wise feed-forward network.
        h = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)  # [B, chunk, D]
        return x + gate_mlp.unsqueeze(1) * self.mlp(h)  # [B, chunk, D]
