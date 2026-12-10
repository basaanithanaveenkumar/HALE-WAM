"""A2C hyperparameters."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from Halo_VLA.rl.mujoco.algorithms.algorithm_config import AlgorithmConfig


class A2CConfig(AlgorithmConfig):
    """See ``docs/rl_mujoco/a2c.md``."""

    type: Literal["a2c"] = "a2c"
    #: steps per environment before each update (the "n" of n-step returns)
    n_steps: int = Field(8, gt=0)
    #: 1.0 gives the original n-step advantage; lower values use GAE
    gae_lambda: float = Field(1.0, ge=0, le=1)
    value_coef: float = Field(0.5, ge=0)
    entropy_coef: float = Field(0.0, ge=0)
    policy_lr: float = Field(7e-4, gt=0)
    value_lr: float = Field(7e-4, gt=0)
    optimizer: Literal["rmsprop", "adam"] = "rmsprop"
    rmsprop_alpha: float = Field(0.99, gt=0, lt=1)
    #: epsilon of either optimizer
    optimizer_eps: float = Field(1e-5, gt=0)
    max_grad_norm: float = Field(0.5, gt=0)
    normalize_advantage: bool = False
