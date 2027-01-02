"""Sizes of the policy and value networks."""

from __future__ import annotations

from typing import Literal

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class NetworkConfig(StrictModel):
    """A Gaussian policy (MLP mean, one learned log-std per action) and an MLP value network."""

    policy_hidden: list[int] = Field(default_factory=lambda: [64, 64])
    value_hidden: list[int] = Field(default_factory=lambda: [64, 64])
    activation: Literal["tanh", "relu", "elu", "gelu"] = "tanh"
    #: starting log standard deviation of every action
    log_std_init: float = 0.0
    #: orthogonal weights (gain sqrt 2 in hidden layers), the usual choice for on-policy RL
    orthogonal_init: bool = True
    #: gain of the policy's last layer: small, so the first actions are near zero
    policy_output_gain: float = Field(0.01, gt=0)
