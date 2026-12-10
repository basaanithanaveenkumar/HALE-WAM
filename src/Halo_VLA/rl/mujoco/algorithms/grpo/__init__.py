"""Group Relative Policy Optimization (Shao et al., 2024, DeepSeekMath) for control."""

from Halo_VLA.rl.mujoco.algorithms.grpo.grpo import GRPO
from Halo_VLA.rl.mujoco.algorithms.grpo.grpo_config import GRPOConfig

__all__ = ["GRPO", "GRPOConfig"]
