"""TRPO hyperparameters."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from Halo_VLA.rl.mujoco.algorithms.algorithm_config import AlgorithmConfig


class TRPOConfig(AlgorithmConfig):
    """See ``docs/rl_mujoco/trpo.md``."""

    type: Literal["trpo"] = "trpo"
    n_steps: int = Field(1024, gt=0)
    gae_lambda: float = Field(0.95, ge=0, le=1)
    #: largest mean KL(old || new) a policy update may cause
    max_kl: float = Field(0.01, gt=0)
    cg_iterations: int = Field(10, gt=0)
    #: added to the Fisher matrix for a stable solve
    cg_damping: float = Field(0.1, ge=0)
    line_search_steps: int = Field(10, gt=0)
    #: each failed line-search step multiplies the step by this
    line_search_shrink: float = Field(0.8, gt=0, lt=1)
    #: accept a step only if it achieves this share of the predicted improvement
    accept_ratio: float = Field(0.1, ge=0)
    entropy_coef: float = Field(0.0, ge=0)
    normalize_advantage: bool = True
    value_lr: float = Field(1e-3, gt=0)
    value_epochs: int = Field(10, gt=0)
    value_minibatch_size: int = Field(64, gt=0)
    max_grad_norm: float = Field(0.5, gt=0)
