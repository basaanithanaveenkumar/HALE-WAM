"""State-value network."""

from __future__ import annotations

import torch

from Halo_VLA.rl.bimanual.policy.normalized_mlp import NormalizedMLP


class Critic(NormalizedMLP):
    """``obs [..., obs_dim]`` -> value ``[...]``."""

    def __init__(self, obs_dim: int) -> None:
        super().__init__(obs_dim, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """``obs [..., obs_dim]`` -> value ``[...]``."""
        value = super().forward(obs)  # [..., 1]
        return value.squeeze(-1)  # [...]
