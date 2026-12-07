"""The ALOHA 2 bimanual bar tasks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from Halo_VLA.inference.rollout.sim_backend import SIM_BACKENDS, SimBackend

CAMERA = "observation.images.exterior_image_1_left"  # overhead view


class AlohaBackend(SimBackend):
    """Seven two-arm tasks from the generator's ``aloha_tasks`` module."""

    scene_variable = "ALOHA_SCENE"
    scene_file = "aloha/scene.xml"

    def __init__(self, sim_dir: str | Path, menagerie_dir: str | Path) -> None:
        super().__init__(sim_dir, menagerie_dir)
        import aloha_runner
        import aloha_tasks
        import mujoco

        self._mujoco, self._tasks_module = mujoco, aloha_tasks
        self._tasks = {task.name: task for task in aloha_tasks.TASKS}
        self._env = aloha_runner.AlohaEnv()
        self._env.cams = [CAMERA]

    @property
    def task_names(self) -> list[str]:
        return list(self._tasks)

    def reset(self, task: str, seed: tuple[int, ...]) -> tuple[str, int] | None:
        self._task = self._tasks[task]
        # 1. Ask the expert whether this scene is solvable, and how long it takes.
        demo, _ = self._env.run(self._task, np.random.default_rng(list(seed)), render=False)
        if demo is None:
            return None
        # 2. Rebuild exactly the same scene for the policy.
        rng = np.random.default_rng(list(seed))
        self._scene = self._task.scene(rng)
        self._env.setup(self._scene, rng)
        self.success_info = {"max_z": 0.0}
        return str(demo["instruction"]), len(demo["states"])

    def frame(self) -> np.ndarray:
        return self._env.frames()[CAMERA]

    def state(self) -> np.ndarray:
        return self._env.state()

    def step(self, action: np.ndarray) -> None:
        self._env.d.ctrl[:] = action
        for _ in range(self._tasks_module.SUBSTEPS):
            self._mujoco.mj_step(self._env.m, self._env.d)
        self.success_info["max_z"] = max(self.success_info["max_z"], float(self._env.bar_pos()[2]))

    def success(self) -> bool:
        return bool(self._task.success(self._env, self._scene, self.success_info))


SIM_BACKENDS.register_module(name="aloha")(AlohaBackend)
