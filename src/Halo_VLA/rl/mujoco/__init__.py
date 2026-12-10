"""On-policy reinforcement learning on MuJoCo tasks: Gymnasium's suite and the ALOHA / G1 scenes.

See ``docs/rl_mujoco.md``. Algorithms live in :mod:`Halo_VLA.rl.mujoco.algorithms`, one
subpackage each, and register themselves in :data:`ALGORITHMS`.
"""

from Halo_VLA.rl.mujoco.registry import ALGORITHMS, ENV_BACKENDS, TASK_SCENES

__all__ = ["ALGORITHMS", "ENV_BACKENDS", "TASK_SCENES"]
