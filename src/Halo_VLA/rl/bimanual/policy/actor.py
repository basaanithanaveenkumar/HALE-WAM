"""Gaussian policy."""

from __future__ import annotations

import math

import torch
from torch import nn

from Halo_VLA.rl.bimanual.policy.normalized_mlp import NormalizedMLP


class Actor(NormalizedMLP):
    """The MLP gives the action mean; one learned log standard deviation per action."""

    def __init__(self, obs_dim: int, act_dim: int, initial_std: float = 0.1) -> None:
        super().__init__(obs_dim, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(initial_std)))

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        """``obs [..., obs_dim]`` -> action distribution over ``[..., act_dim]``."""
        mean = self(obs)  # [..., act_dim]
        return torch.distributions.Normal(mean, self.log_std.exp())
