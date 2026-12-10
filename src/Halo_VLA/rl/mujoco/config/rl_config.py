"""One RL run as one YAML file."""

from __future__ import annotations

from typing import Any

from hale_core.config.sections.common import StrictModel
from hale_core.registry import register_config
from pydantic import Field

from Halo_VLA.rl.mujoco.config.env_config import EnvConfig
from Halo_VLA.rl.mujoco.config.network_config import NetworkConfig
from Halo_VLA.rl.mujoco.config.train_config import TrainConfig


@register_config("mujoco_rl")
class RLConfig(StrictModel):
    """Environment, networks, training loop and the algorithm.

    ``algorithm`` holds ``type`` (a key of ``ALGORITHMS``) and that algorithm's own settings;
    it is validated by the algorithm's ``config_class`` when the run starts.
    """

    variant: str = "mujoco_rl"
    env: EnvConfig = Field(default_factory=EnvConfig)
    network: NetworkConfig = Field(default_factory=NetworkConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    algorithm: dict[str, Any] = Field(default_factory=dict)
