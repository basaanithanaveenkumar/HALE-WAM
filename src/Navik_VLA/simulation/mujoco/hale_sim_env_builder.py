"""The ALOHA and G1 tasks of the generated datasets, as Gymnasium environments."""

from __future__ import annotations

import gymnasium as gym
from gymnasium.wrappers import TimeLimit

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.simulation.mujoco.env_builder import EnvBuilder
from Navik_VLA.simulation.mujoco.hale_sim.hale_sim_env import HaleSimEnv
from Navik_VLA.simulation.mujoco.registry import ENV_BACKENDS, TASK_SCENES

#: episode length when ``env.max_episode_steps`` is not set: 20 s at 15 steps per second
DEFAULT_EPISODE_STEPS = 300


class HaleSimEnvBuilder(EnvBuilder):
    """``env.id`` is ``<robot>/<task>``, for example ``aloha/push_bar_with_grippers``."""

    def build(self) -> gym.Env:
        robot, _, task = self.config.id.partition("/")
        if not task or robot not in TASK_SCENES:
            raise NavikVLAConfigError(
                f"hale_sim id {self.config.id!r} must be <robot>/<task> with robot in "
                f"{sorted(TASK_SCENES)}"
            )
        settings = self.config.hale_sim
        scene = TASK_SCENES.get(robot)(task, settings.sim_dir, settings.menagerie_dir)
        steps = self.config.max_episode_steps or DEFAULT_EPISODE_STEPS
        return TimeLimit(HaleSimEnv(scene, settings), steps)


ENV_BACKENDS.register_module(name="hale_sim")(HaleSimEnvBuilder)
