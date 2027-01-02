"""The whole bimanual RL run as one YAML file."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from hale_core.registry import register_config
from pydantic import Field

from Navik_VLA.rl.config.bc_config import BCConfig
from Navik_VLA.rl.config.ppo_config import PPOConfig
from Navik_VLA.simulation.config.datagen_config import DatagenConfig
from Navik_VLA.simulation.config.env_config import EnvConfig
from Navik_VLA.simulation.config.eval_config import EvalConfig
from Navik_VLA.simulation.config.scene_config import SceneConfig


@register_config("bimanual_rl")
class BimanualConfig(StrictModel):
    """Scene, environment and the settings of every stage."""

    variant: str = "bimanual_rl"
    bc_warm_start: bool = False  # Direct RL by default; pass --ckpt or set bc_warm_start=true to warm-start
    scene: SceneConfig = Field(default_factory=SceneConfig)
    env: EnvConfig = Field(default_factory=EnvConfig)
    datagen: DatagenConfig = Field(default_factory=DatagenConfig)
    bc: BCConfig = Field(default_factory=BCConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
