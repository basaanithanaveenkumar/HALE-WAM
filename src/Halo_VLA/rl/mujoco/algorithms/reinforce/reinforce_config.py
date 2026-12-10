"""REINFORCE hyperparameters."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from Halo_VLA.rl.mujoco.algorithms.algorithm_config import AlgorithmConfig


class REINFORCEConfig(AlgorithmConfig):
    """See ``docs/rl_mujoco/reinforce.md``."""

    type: Literal["reinforce"] = "reinforce"
    episodes_per_update: int = Field(16, gt=0)
    #: weight each action by the return after it (``False``: by the whole episode's return)
    reward_to_go: bool = True
    #: subtracted from the returns: nothing, a running average, or a learned V(s)
    baseline: Literal["none", "moving_average", "value"] = "value"
    #: weight of the old average in the ``moving_average`` baseline
    baseline_momentum: float = Field(0.9, ge=0, lt=1)
    normalize_advantage: bool = True
    entropy_coef: float = Field(0.0, ge=0)
    policy_lr: float = Field(5e-4, gt=0)
    max_grad_norm: float = Field(1.0, gt=0)
    #: value baseline fit
    value_lr: float = Field(1e-3, gt=0)
    value_epochs: int = Field(5, gt=0)
    value_minibatch_size: int = Field(64, gt=0)
