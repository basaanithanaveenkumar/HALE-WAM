"""The two Unitree G1 box tasks (fixed pelvis, whole upper body)."""

from __future__ import annotations

import numpy as np

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.simulation.mujoco.hale_sim.generator_modules import GeneratorModules
from Navik_VLA.simulation.mujoco.hale_sim.task_scene import TaskScene
from Navik_VLA.simulation.mujoco.registry import TASK_SCENES

#: the side table stands this far beyond the front table's centre, before turning (m)
TABLE_OFFSET = 0.04


def _modules(sim_dir: str, menagerie_dir: str) -> GeneratorModules:
    return GeneratorModules(sim_dir, menagerie_dir, "G1_SCENE", "unitree_g1/scene.xml")


class G1TaskScene(TaskScene):
    """29 actuators; the box is squeezed between the palms, so there is no gripper."""

    def __init__(self, task: str, sim_dir: str, menagerie_dir: str) -> None:
        _modules(sim_dir, menagerie_dir).load()
        import g1_env
        import g1_tasks

        tasks = {t["name"]: t for t in g1_tasks.TASKS}
        if task not in tasks:
            raise NavikVLAConfigError(f"unknown G1 task {task!r}; choose from {sorted(tasks)}")
        self._task, self._tasks_module = tasks[task], g1_tasks
        self.env = g1_env.G1Env()
        self.model, self.data, self.substeps = self.env.m, self.env.d, g1_env.SUBSTEPS
        self._dofs = [self.model.jnt_dofadr[j] for j in self.env.act_joint]
        self._sites = [self.env.arm[side]["site"] for side in ("left", "right")]

    @classmethod
    def task_names(cls, sim_dir: str, menagerie_dir: str) -> list[str]:
        _modules(sim_dir, menagerie_dir).load()
        import g1_tasks

        return [task["name"] for task in g1_tasks.TASKS]

    def reset(self, rng: np.random.Generator) -> None:
        self._scene = self._tasks_module.make_scene(rng, self._task["carry"])
        self.env.cy_cur = self._scene.cy
        self._tasks_module.setup(self.env, self._scene, rng)
        self._start_height = float(self.env.box_pos()[2])
        self._info = {"max_z": self._start_height}

    def _after_step(self) -> None:
        self._info["max_z"] = max(self._info["max_z"], float(self.env.box_pos()[2]))

    @property
    def gripper_actuators(self) -> list[int]:
        return []

    def joint_positions(self) -> np.ndarray:
        return self.env.state()

    def joint_velocities(self) -> np.ndarray:
        return self.data.qvel[self._dofs]

    def object_pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q, v = self.env.box_q, self.env.box_v
        return self.data.qpos[q : q + 3], self.data.qpos[q + 3 : q + 7], self.data.qvel[v : v + 3]

    def goal(self) -> np.ndarray:
        s = self._scene
        if not s.th_goal:  # lift and hold: back where it started
            return np.array([s.cx, s.cy, s.zr])
        centre = self._tasks_module.rz(s.th_goal) @ np.array([s.cx + TABLE_OFFSET, s.cy, 0.0])
        return np.array([centre[0], centre[1], s.zr])

    def hands(self) -> np.ndarray:
        return self.data.site_xpos[self._sites]

    def grasp_points(self) -> np.ndarray:
        # palms press on the box's sides along its y axis; the robot's left is +y
        axis = self.data.xmat[self.env.box_body].reshape(3, 3)[:, 1]
        centre = self.env.box_pos()
        return np.stack([centre + self._scene.hw * axis, centre - self._scene.hw * axis])

    def success(self) -> bool:
        return bool(self._task["success"](self.env, self._scene, self._info))


TASK_SCENES.register_module(name="g1")(G1TaskScene)
