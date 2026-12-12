"""PPO hyperparameters; the defaults are the paper's MuJoCo settings."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from Halo_VLA.rl.mujoco.algorithms.algorithm_config import AlgorithmConfig


class PPOConfig(AlgorithmConfig):
    """See ``docs/rl_mujoco/ppo.md`` for what each one does."""

    type: Literal["ppo"] = "ppo"
    #: steps per environment in one rollout
    n_steps: int = Field(2048, gt=0)
    gae_lambda: float = Field(0.95, ge=0, le=1)
    #: passes over each rollout
    epochs: int = Field(10, gt=0)
    minibatch_size: int = Field(64, gt=0)
    #: the policy ratio is clipped to [1 - clip_range, 1 + clip_range]
    clip_range: float = Field(0.2, gt=0)
    #: clip the value change too (``None``: plain squared error)
    clip_range_value: float | None = Field(None, gt=0)
    value_coef: float = Field(0.5, ge=0)
    entropy_coef: float = Field(0.0, ge=0)
    policy_lr: float = Field(3e-4, gt=0)
    value_lr: float = Field(3e-4, gt=0)
    adam_eps: float = Field(1e-5, gt=0)
    max_grad_norm: float = Field(0.5, gt=0)
    normalize_advantage: bool = True
    #: stop the epochs once the approximate KL passes 1.5 x this (``None``: never)
    target_kl: float | None = Field(None, gt=0)
