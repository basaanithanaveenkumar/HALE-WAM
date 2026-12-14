"""A fixed-length rollout of every environment, time first."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RolloutBatch:
    """Tensors are ``[T, N, ...]``: ``T`` steps of ``N`` environments.

    Args:
        observations: normalised observations the actions were chosen from.
        actions: sampled (unclipped) actions.
        log_probs: their log-probabilities under the policy that sampled them.
        rewards: rewards after scaling.
        values: ``V(observations)``; zeros without a value network.
        next_values: value of the state after each step (see :func:`generalized_advantage`).
        terminated: the step ended its episode in a terminal state.
        episode_ends: the step ended its episode (terminal or time limit).
    """

    observations: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    rewards: torch.Tensor
    values: torch.Tensor
    next_values: torch.Tensor
    terminated: torch.Tensor
    episode_ends: torch.Tensor

    @property
    def num_steps(self) -> int:
        """Environment steps in the batch, ``T * N``."""
        return self.rewards.numel()
