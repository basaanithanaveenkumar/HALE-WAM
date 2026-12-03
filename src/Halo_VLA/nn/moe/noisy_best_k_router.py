"""Top-k gating with learned Gaussian exploration noise."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from Halo_VLA.nn.moe.registry import ROUTERS
from Halo_VLA.nn.moe.router import Router


@ROUTERS.register_module(name="noisy_best_k")
class NoiseBestKRouter(Router):
    """While training, perturb the logits with noise of a learned scale so every expert gets tried.

    Args:
        emb_dim: token width.
        num_exprts: number of routed experts.
        best_k: experts selected per token.
    """

    def __init__(self, emb_dim: int, num_exprts: int, best_k: int) -> None:
        super().__init__(best_k)
        self.bestk_layer = nn.Linear(emb_dim, num_exprts)
        self.noise_linear = nn.Linear(emb_dim, num_exprts)

    @property
    def gate_layer(self) -> nn.Linear:
        return self.bestk_layer

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        # 1. The clean scores.
        logits = self.bestk_layer(x)  # [..., E]
        # 2. Evaluation is deterministic; the noise layer is only run while training.
        if not self.training:
            return logits
        scale = F.softplus(self.noise_linear(x))  # [..., E]
        return logits + torch.randn_like(logits) * scale  # [..., E]
