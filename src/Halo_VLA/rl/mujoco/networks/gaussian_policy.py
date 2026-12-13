"""A diagonal Gaussian policy for continuous actions."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Independent, Normal

from Halo_VLA.rl.mujoco.config.network_config import NetworkConfig
from Halo_VLA.rl.mujoco.networks.mlp import MLP


class GaussianPolicy(nn.Module):
    """``a ~ N(mean(s), diag(exp(log_std)^2))``. The standard deviation does not depend on the
    state; it is a learned vector, as in the PPO and TRPO papers' MuJoCo experiments.

    Actions are not squashed: the environment wrapper clips them to ``[-1, 1]``, and the
    log-probability is of the unclipped action that was sampled.
    """

    def __init__(self, observation_size: int, action_size: int, config: NetworkConfig) -> None:
        super().__init__()
        self.mean = MLP(
            observation_size,
            action_size,
            config.policy_hidden,
            config.activation,
            config.orthogonal_init,
            config.policy_output_gain,
        )
        self.log_std = nn.Parameter(torch.full((action_size,), float(config.log_std_init)))

    def distribution(self, observations: torch.Tensor) -> Independent:
        """The action distribution for ``observations [B, obs]``; its events are ``[act]``."""
        return Independent(Normal(self.mean(observations), self.log_std.exp()), 1)

    @torch.no_grad()
    def act(
        self, observations: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(actions [B, act], log_probs [B])``; ``deterministic`` takes the mean."""
        distribution = self.distribution(observations)
        actions = distribution.mean if deterministic else distribution.sample()
        return actions, distribution.log_prob(actions)
