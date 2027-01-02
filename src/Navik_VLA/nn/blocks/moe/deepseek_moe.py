"""DeepSeek-style mixture of experts: always-on shared experts plus routed experts."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS
from Navik_VLA.nn.layers.moe.expert import Expert
from Navik_VLA.nn.layers.moe.registry import build_router


@BLOCKS.register_module(name="deepseek_moe")
class DeepseekMoE(nn.Module):
    """Every token passes all shared experts and its ``best_k`` routed experts.

    Args:
        emb_dim: token width.
        hid_dim: hidden width of every expert.
        num_routed_experts: experts the router chooses from.
        best_k: routed experts per token.
        num_shared_experts: experts every token uses.
        router: name in :data:`~Navik_VLA.nn.moe.ROUTERS`.
    """

    input_ports = (PortSpec("x", ("B", "S", "D"), "floating"),)
    output_ports = (PortSpec("output", ("B", "S", "D"), "floating"),)

    def __init__(
        self,
        emb_dim: int,
        hid_dim: int,
        num_routed_experts: int,
        best_k: int,
        num_shared_experts: int,
        router: str = "noisy_best_k",
    ) -> None:
        super().__init__()
        self.router = build_router(router, emb_dim, num_routed_experts, best_k)
        self.shared_experts = nn.ModuleList([Expert(emb_dim, hid_dim) for _ in range(num_shared_experts)])
        self.routed_experts = nn.ModuleList([Expert(emb_dim, hid_dim) for _ in range(num_routed_experts)])
        self.best_k = best_k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x [B, S, D]`` -> ``[B, S, D]``."""
        batch, length, width = x.shape
        flat = x.reshape(-1, width)  # [B*S, D]
        # 1. Shared experts see every token.
        shared = sum((expert(flat) for expert in self.shared_experts), torch.zeros_like(flat))  # [B*S, D]
        # 2. The router picks experts and weights per token.
        weights, indices = self.router(flat)  # [B*S, E], [B*S, K]
        # 3. Each routed expert runs only on the tokens that chose it.
        routed = torch.zeros_like(flat)  # [B*S, D]
        for i, expert in enumerate(self.routed_experts):
            chosen = (indices == i).any(dim=-1)  # [B*S]
            if chosen.any():
                routed[chosen] += expert(flat[chosen]) * weights[chosen, i].unsqueeze(1)  # [n, D]
        return (routed + shared).reshape(batch, length, width)  # [B, S, D]
