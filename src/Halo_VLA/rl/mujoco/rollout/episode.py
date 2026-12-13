"""One complete episode."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Episode:
    """Args:
    observations: normalised observations ``[T, obs]``.
    actions: sampled actions ``[T, act]``.
    log_probs: under the sampling policy ``[T]``.
    rewards: raw rewards ``[T]``.
    seed: the reset seed; equal seeds give equal starting states.
    terminated: ended in a terminal state rather than at the time limit.
    success: the environment's ``is_success`` at the end (``False`` when it has none).
    """

    observations: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    rewards: torch.Tensor
    seed: int
    terminated: bool
    success: bool

    @property
    def length(self) -> int:
        return int(self.rewards.shape[0])

    @property
    def total_reward(self) -> float:
        return float(self.rewards.sum())
