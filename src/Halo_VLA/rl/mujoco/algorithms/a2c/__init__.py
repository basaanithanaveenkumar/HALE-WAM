"""Advantage Actor-Critic (synchronous A3C, Mnih et al., 2016)."""

from Halo_VLA.rl.mujoco.algorithms.a2c.a2c import A2C
from Halo_VLA.rl.mujoco.algorithms.a2c.a2c_config import A2CConfig

__all__ = ["A2C", "A2CConfig"]
