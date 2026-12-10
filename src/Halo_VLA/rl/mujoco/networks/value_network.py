"""The state-value function ``V(s)``."""

from __future__ import annotations

import torch
from torch import nn

from Halo_VLA.rl.mujoco.config.network_config import NetworkConfig
from Halo_VLA.rl.mujoco.networks.mlp import MLP


class ValueNetwork(nn.Module):
    """An MLP with one output: the expected discounted return from a state."""

    def __init__(self, observation_size: int, config: NetworkConfig) -> None:
        super().__init__()
        self.body = MLP(
            observation_size, 1, config.value_hidden, config.activation, config.orthogonal_init
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """``[B, obs]`` -> ``[B]``."""
        return self.body(observations).squeeze(-1)
