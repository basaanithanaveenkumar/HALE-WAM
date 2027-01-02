"""The ALOHA 2 bimanual generator."""

from __future__ import annotations

import numpy as np

from Navik_VLA.data.generation.sim_replay import REPLAY_ROBOTS
from Navik_VLA.data.generation.sim_replay.replay_robot import ReplayRobot


@REPLAY_ROBOTS.register_module(name="aloha")
class AlohaReplayRobot(ReplayRobot):
    """Overhead and operator cameras (the recorded ones) and both wrist cameras."""

    robot_type = "aloha"
    max_attempts = 20  # as in generate_aloha.py

    def __init__(self, backend) -> None:
        super().__init__(backend)
        import aloha_tasks

        self._tasks_module = aloha_tasks
        self.cameras = dict(aloha_tasks.CAMERAS)

    @property
    def fps(self) -> int:
        return self._tasks_module.FPS

    def task_for(self, episode: int):
        tasks = self._tasks_module.TASKS
        return tasks[episode % len(tasks)]

    def run(self, task, rng: np.random.Generator, render: bool) -> dict | None:
        return self.env.run(task, rng, render=render)[0]

    def joint_names(self) -> list[str]:
        m = self.model
        return [m.joint(int(m.actuator_trnid[i, 0])).name for i in range(m.nu)]

    def writer(self):
        import lerobot_writer

        return lerobot_writer

    def family(self, task) -> str:
        return task.name

    def state_names(self) -> list[str]:
        return list(self._tasks_module.STATE_NAMES)
