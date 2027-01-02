"""One toy VITA run, as read from YAML."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field

from Navik_VLA.core.config.sections.vita.vita_model_config import VitaModelConfig
from Navik_VLA.core.config.sections.vita.vita_train_config import VitaTrainConfig


class VitaToyConfig(StrictModel):
    """``configs/vita/*.yaml``; ``inherits:`` works as in the other run configs."""

    name: str = "vita_toy"
    seed: int = 0
    device: str = "auto"
    horizon: int = 32
    image_size: int = 32
    eval_samples: int = 2000
    eval_steps: list[int] = Field(default_factory=lambda: [1, 2, 10])
    output_dir: str = "outputs/vita_toy"
    model: VitaModelConfig = Field(default_factory=VitaModelConfig)
    train: VitaTrainConfig = Field(default_factory=VitaTrainConfig)
