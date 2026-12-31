"""Trust Region Policy Optimization (Schulman et al., 2015)."""

from Halo_VLA.rl.mujoco.algorithms.trpo.conjugate_gradient import conjugate_gradient
from Halo_VLA.rl.mujoco.algorithms.trpo.trpo import TRPO
from Halo_VLA.rl.mujoco.algorithms.trpo.trpo_config import TRPOConfig

__all__ = ["TRPO", "TRPOConfig", "conjugate_gradient"]
