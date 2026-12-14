"""The whole VLM-rewarded PPO run as one YAML file."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from hale_core.registry import register_config
from pydantic import Field

from Halo_VLA.rl.bimanual.config.env_config import EnvConfig
from Halo_VLA.rl.bimanual.config.ppo_config import PPOConfig
from Halo_VLA.rl.bimanual.config.scene_config import SceneConfig
from Halo_VLA.rl.vlm_ppo.config.judge_config import JudgeConfig
from Halo_VLA.rl.vlm_ppo.config.pretrain_config import PretrainConfig
from Halo_VLA.rl.vlm_ppo.config.task_config import TaskConfig
from Halo_VLA.rl.vlm_ppo.config.trunk_config import TrunkConfig


@register_config("vlm_ppo")
class VlmPpoConfig(StrictModel):
    """Scene, task, judge, trunk, pretraining and PPO settings."""

    variant: str = "vlm_ppo"
    device: str = "auto"
    output_dir: str = "outputs/vlm_ppo"
    scene: SceneConfig = Field(default_factory=SceneConfig)
    env: EnvConfig = Field(default_factory=EnvConfig)
    task: TaskConfig = Field(default_factory=TaskConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    trunk: TrunkConfig = Field(default_factory=TrunkConfig)
    pretrain: PretrainConfig = Field(default_factory=PretrainConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)
    #: initial exploration standard deviation of the actor (action units)
    initial_std: float = Field(0.03, gt=0)
    eval_episodes: int = Field(16, gt=0)
    eval_first_seed: int = 10_000
    tensorboard: bool = True
