"""The whole VLM-rewarded RL run (PPO, GRPO, ReinFlow, FPO, Flow-GRPO, or RAM) as one YAML file."""

from __future__ import annotations

from typing import Literal

from hale_core.config.sections.common import StrictModel
from hale_core.registry import register_config
from pydantic import Field

from Halo_VLA.rl.algorithms.flow_grpo.flow_grpo_config import FlowGRPOConfig
from Halo_VLA.rl.algorithms.fpo.fpo_config import FPOConfig
from Halo_VLA.rl.algorithms.pi_rl.pi_rl_config import PiRLConfig
from Halo_VLA.rl.algorithms.ram.ram_config import RAMConfig
from Halo_VLA.rl.algorithms.reinflow.reinflow_config import ReinFlowConfig
from Halo_VLA.rl.config.grpo_config import GRPOConfig
from Halo_VLA.rl.config.judge_config import JudgeConfig
from Halo_VLA.rl.config.ppo_config import PPOConfig
from Halo_VLA.rl.config.pretrain_config import PretrainConfig
from Halo_VLA.rl.config.rl_viz_config import RlVizConfig
from Halo_VLA.rl.config.trunk_config import TrunkConfig
from Halo_VLA.simulation.config.env_config import EnvConfig
from Halo_VLA.simulation.config.scene_config import SceneConfig
from Halo_VLA.simulation.config.task_config import TaskConfig


@register_config("vlm_ppo")
class VlmPpoConfig(StrictModel):
    """Scene, task, judge, trunk, pretraining and RL algorithm settings."""

    variant: str = "vlm_ppo"
    device: str = "auto"
    output_dir: str = "outputs/vlm_ppo"
    algorithm: Literal["ppo", "grpo", "reinflow", "fpo", "flow_grpo", "ram", "pi_rl"] = "ppo"
    bc_warm_start: bool = False  # RL fine-tuning runs directly without a Behavior Cloning warm-start stage
    init_from: str | None = None  # optional Stage 1-3 HaloVLM checkpoint .pt to warm-start trunk.vlm before RL
    scene: SceneConfig = Field(default_factory=SceneConfig)
    env: EnvConfig = Field(default_factory=EnvConfig)
    task: TaskConfig = Field(default_factory=TaskConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    trunk: TrunkConfig = Field(default_factory=TrunkConfig)
    pretrain: PretrainConfig = Field(default_factory=PretrainConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)
    grpo: GRPOConfig = Field(default_factory=GRPOConfig)
    reinflow: ReinFlowConfig = Field(default_factory=ReinFlowConfig)
    fpo: FPOConfig = Field(default_factory=FPOConfig)
    flow_grpo: FlowGRPOConfig = Field(default_factory=FlowGRPOConfig)
    ram: RAMConfig = Field(default_factory=RAMConfig)
    pi_rl: PiRLConfig = Field(default_factory=PiRLConfig)
    #: initial exploration standard deviation of the actor (action units)
    initial_std: float = Field(0.08, gt=0)
    eval_episodes: int = Field(16, gt=0)
    eval_first_seed: int = 10_000
    tensorboard: bool = True
    gpu_monitor: bool = False
    gpu_gap_threshold: float = Field(20.0, ge=0.0, le=100.0)
    viz: RlVizConfig = Field(default_factory=RlVizConfig)
