"""Behaviour cloning of the trunk before it is frozen."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class PretrainConfig(StrictModel):
    """The demonstrations and how long to train on them."""

    episodes: int = Field(150, gt=0)
    #: lift height of the scripted demonstrator (m); deliberately low, so PPO has room to improve
    demo_lift: float = Field(0.04, gt=0)
    #: noise added to the executed actions (in action units); the labels stay clean
    noise: float = Field(0.05, ge=0)
    epochs: int = Field(8, gt=0)
    batch_size: int = Field(64, gt=0)
    lr: float = Field(3e-4, gt=0)
    seed: int = 0
    checkpoint: str = "outputs/vlm_ppo/bc.pt"
