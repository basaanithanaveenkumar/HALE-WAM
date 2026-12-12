"""GRPO hyperparameters."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from Halo_VLA.rl.mujoco.algorithms.algorithm_config import AlgorithmConfig


class GRPOConfig(AlgorithmConfig):
    """See ``docs/rl_mujoco/grpo.md``."""

    type: Literal["grpo"] = "grpo"
    #: episodes from the same starting state; they differ only by the sampled actions
    group_size: int = Field(8, gt=1)
    #: different starting states per update
    groups_per_update: int = Field(4, gt=0)
    #: ``outcome``: one advantage per episode from its return; ``process``: per step, the sum of
    #: the group-normalised rewards from that step on
    supervision: Literal["outcome", "process"] = "outcome"
    #: divide by the group's standard deviation (``False``: only subtract the mean, Dr. GRPO)
    normalize_std: bool = True
    #: average each episode's loss over its steps before averaging episodes (``False``: one
    #: average over all steps, Dr. GRPO)
    length_normalize: bool = True
    #: full-batch passes over each batch of episodes
    epochs: int = Field(10, gt=0)
    clip_range: float = Field(0.2, gt=0)
    #: weight of the KL penalty to the reference policy (0 turns it off)
    kl_coef: float = Field(0.0, ge=0)
    #: copy the policy into the reference every this many updates (0: keep the initial policy)
    reference_update_every: int = Field(0, ge=0)
    entropy_coef: float = Field(0.0, ge=0)
    policy_lr: float = Field(3e-4, gt=0)
    max_grad_norm: float = Field(0.5, gt=0)
    #: added to the group's standard deviation
    std_eps: float = Field(1e-6, gt=0)
