"""Deterministic top-k gating."""

from __future__ import annotations

import torch
from torch import nn

from Halo_VLA.nn.moe.registry import ROUTERS
from Halo_VLA.nn.moe.router import Router


@ROUTERS.register_module(name="best_k")
class BestKRouter(Router):
    """Route each token to its ``best_k`` highest-scoring experts, without exploration noise.

    Args:
        emb_dim: token width.
        num_exprts: number of routed experts.
        best_k: experts selected per token.
    """

    def __init__(self, emb_dim: int, num_exprts: int, best_k: int) -> None:
        super().__init__(best_k)
        self.expert_proj = nn.Linear(emb_dim, num_exprts)

    @property
    def gate_layer(self) -> nn.Linear:
        return self.expert_proj

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.expert_proj(x)  # [..., E]
