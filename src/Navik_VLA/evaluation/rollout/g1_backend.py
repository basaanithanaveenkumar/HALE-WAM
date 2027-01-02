"""The Unitree G1 box tasks (fixed pelvis)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from Navik_VLA.evaluation.rollout.sim_backend import SIM_BACKENDS, SimBackend

CAMERA = "observation.images.exterior_image_1_left"  # third-person view


class G1Backend(SimBackend):
    """Two whole-upper-body tasks from the generator's ``g1_tasks`` module."""

    display_name = "MuJoCo · Unitree G1"
    scene_variable = "G1_SCENE"
    scene_file = "unitree_g1/scene.xml"

    def __init__(self, sim_dir: str | Path, menagerie_dir: str | Path) -> None:
        super().__init__(sim_dir, menagerie_dir)
        import g1_env
        import g1_tasks
        import mujoco

        self._mujoco, self._module, self._tasks_module = mujoco, g1_env, g1_tasks
        self._tasks = {task["name"]: task for task in g1_tasks.TASKS}
        self._env = g1_env.G1Env()
        self._env.cams = [CAMERA]

    @property
    def task_names(self) -> list[str]:
        return list(self._tasks)

    def reset(self, task: str, seed: tuple[int, ...]) -> tuple[str, int] | None:
        self._task = self._tasks[task]
        # 1. Ask the expert whether this scene is solvable, and how long it takes.
        demo, _, _ = self._tasks_module.run(
            self._env, self._task, np.random.default_rng(list(seed))
        )
        if demo is None:
            return None
        # 2. Rebuild exactly the same scene for the policy.
        rng = np.random.default_rng(list(seed))
        self._scene = self._tasks_module.make_scene(rng, self._task["carry"])
        self._env.cy_cur = self._scene.cy
        self._tasks_module.setup(self._env, self._scene, rng)
        self.success_info = {"max_z": 0.0}
        self.expert_actions = np.asarray(demo["actions"])
        return str(demo["instruction"]), len(demo["states"])

    def frame(self) -> np.ndarray:
        return self._env.frames()[CAMERA]

    def state(self) -> np.ndarray:
        return self._env.state()

    def step(self, action: np.ndarray) -> None:
        self._env.d.ctrl[:] = action
        for _ in range(self._module.SUBSTEPS):
            self._mujoco.mj_step(self._env.m, self._env.d)
        self.success_info["max_z"] = max(self.success_info["max_z"], float(self._env.box_pos()[2]))

    def success(self) -> bool:
        return bool(self._task["success"](self._env, self._scene, self.success_info))


SIM_BACKENDS.register_module(name="g1")(G1Backend)
