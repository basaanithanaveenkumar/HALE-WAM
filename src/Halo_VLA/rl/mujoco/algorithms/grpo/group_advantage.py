"""Advantages relative to the other episodes of the same group."""

from __future__ import annotations

import torch

from Halo_VLA.rl.mujoco.rollout.advantage import discounted_returns
from Halo_VLA.rl.mujoco.rollout.episode import Episode


def group_advantages(
    group: list[Episode], gamma: float, supervision: str, normalize_std: bool, eps: float
) -> list[torch.Tensor]:
    """One tensor ``[T_i]`` per episode of ``group``.

    ``outcome``: every step of episode ``i`` gets ``(R_i - mean R) / std R`` with ``R`` the
    discounted return from the start. ``process``: every reward is normalised by the mean and
    std of all rewards in the group, and step ``t`` gets the (discounted) sum from ``t`` on.
    """
    if supervision == "outcome":
        totals = torch.stack([discounted_returns(e.rewards, gamma)[0] for e in group])
        scores = totals - totals.mean()
        if normalize_std:
            scores = scores / (totals.std() + eps)
        return [score.expand(e.length).clone() for score, e in zip(scores, group, strict=True)]
    rewards = torch.cat([e.rewards for e in group])
    mean, std = rewards.mean(), rewards.std() if normalize_std else torch.tensor(1.0)
    return [discounted_returns((e.rewards - mean) / (std + eps), gamma) for e in group]
