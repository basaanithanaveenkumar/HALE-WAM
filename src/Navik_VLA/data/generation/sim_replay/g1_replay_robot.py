"""The Unitree G1 generator (fixed pelvis)."""

from __future__ import annotations

import numpy as np

from Navik_VLA.data.generation.sim_replay import REPLAY_ROBOTS
from Navik_VLA.data.generation.sim_replay.replay_robot import ReplayRobot


@REPLAY_ROBOTS.register_module(name="g1")
class G1ReplayRobot(ReplayRobot):
    """The world camera (static) and the head camera on the torso (moves with the waist)."""

    robot_type = "unitree_g1"
    max_attempts = 30  # as in generate_g1.py

    def __init__(self, backend) -> None:
        super().__init__(backend)
        import g1_env
        import g1_tasks

        self._env_module, self._tasks_module = g1_env, g1_tasks
        self.cameras = dict(g1_env.CAMERAS)

    @property
    def fps(self) -> int:
        return self._env_module.FPS

    def task_for(self, episode: int):
        tasks = self._tasks_module.TASKS
        return tasks[episode % len(tasks)]

    def run(self, task, rng: np.random.Generator, render: bool) -> dict | None:
        return self._tasks_module.run(self.env, task, rng, render=render)[0]

    def joint_names(self) -> list[str]:
        return list(self.env.act_names)

    def writer(self):
        import lerobot_writer

        return lerobot_writer

    def family(self, task) -> str:
        return task["name"]

    def state_names(self) -> list[str]:
        return list(self.env.act_names)
