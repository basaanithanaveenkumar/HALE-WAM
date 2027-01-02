"""The whole VLM-rewarded RL run (PPO or GRPO) as one YAML file."""

from __future__ import annotations

from typing import Literal

from hale_core.config.sections.common import StrictModel
from hale_core.registry import register_config
from pydantic import Field

from Navik_VLA.rl.config.grpo_config import GRPOConfig
from Navik_VLA.rl.config.judge_config import JudgeConfig
from Navik_VLA.rl.config.ppo_config import PPOConfig
from Navik_VLA.rl.config.pretrain_config import PretrainConfig
from Navik_VLA.rl.config.rl_viz_config import RlVizConfig
from Navik_VLA.rl.config.trunk_config import TrunkConfig
from Navik_VLA.simulation.config.env_config import EnvConfig
from Navik_VLA.simulation.config.scene_config import SceneConfig
from Navik_VLA.simulation.config.task_config import TaskConfig


@register_config("vlm_ppo")
class VlmPpoConfig(StrictModel):
    """Scene, task, judge, trunk, pretraining and PPO/GRPO settings."""

    variant: str = "vlm_ppo"
    device: str = "auto"
    output_dir: str = "outputs/vlm_ppo"
    algorithm: Literal["ppo", "grpo"] = "ppo"
    bc_warm_start: bool = False  # RL fine-tuning runs directly without a Behavior Cloning warm-start stage
    init_from: str | None = None  # optional Stage 1-3 NavikVLM checkpoint .pt to warm-start trunk.vlm before RL
    scene: SceneConfig = Field(default_factory=SceneConfig)
    env: EnvConfig = Field(default_factory=EnvConfig)
    task: TaskConfig = Field(default_factory=TaskConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    trunk: TrunkConfig = Field(default_factory=TrunkConfig)
    pretrain: PretrainConfig = Field(default_factory=PretrainConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)
    grpo: GRPOConfig = Field(default_factory=GRPOConfig)
    #: initial exploration standard deviation of the actor (action units)
    initial_std: float = Field(0.08, gt=0)
    eval_episodes: int = Field(16, gt=0)
    eval_first_seed: int = 10_000
    tensorboard: bool = True
    gpu_monitor: bool = False
    gpu_gap_threshold: float = Field(20.0, ge=0.0, le=100.0)
    viz: RlVizConfig = Field(default_factory=RlVizConfig)
