"""Returns and advantages from rewards."""

from __future__ import annotations

import torch


def generalized_advantage(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    episode_ends: torch.Tensor,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE (Schulman et al., 2016) over ``[T, N]`` tensors, time first.

    ``next_values[t]`` is the value of the state after step ``t``: the last state of the episode
    where it ended, so a time-limit cut still bootstraps, while ``terminated`` removes it.
    ``episode_ends`` stops the advantage from running into the next episode.
    ``lam = 1`` gives n-step Monte-Carlo advantages, ``lam = 0`` one-step TD errors.

    Returns:
        ``(advantages, returns)``, both ``[T, N]``; ``returns = advantages + values``.
    """
    keep = 1.0 - terminated.float()
    cont = 1.0 - episode_ends.float()
    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(rewards.shape[0])):
        delta = rewards[t] + gamma * keep[t] * next_values[t] - values[t]
        running = delta + gamma * lam * cont[t] * running
        advantages[t] = running
    return advantages, advantages + values


def discounted_returns(rewards: torch.Tensor, gamma: float) -> torch.Tensor:
    """``G_t = r_t + gamma * G_{t+1}`` for one episode ``[T]``, ending at zero."""
    returns = torch.zeros_like(rewards)
    running = torch.zeros((), dtype=rewards.dtype)
    for t in reversed(range(rewards.shape[0])):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns
