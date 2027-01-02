"""The seven ALOHA 2 bar tasks."""

from __future__ import annotations

import numpy as np

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.simulation.mujoco.hale_sim.generator_modules import GeneratorModules
from Navik_VLA.simulation.mujoco.hale_sim.task_scene import TaskScene
from Navik_VLA.simulation.mujoco.registry import TASK_SCENES

#: the gripper fingers sit this far inside each end of the bar in the expert's grasp (m)
GRASP_INSET = 0.045


def _modules(sim_dir: str, menagerie_dir: str) -> GeneratorModules:
    return GeneratorModules(sim_dir, menagerie_dir, "ALOHA_SCENE", "aloha/scene.xml")


class AlohaTaskScene(TaskScene):
    """Two 6-joint arms with parallel grippers and a bar on stands. 14 actuators."""

    def __init__(self, task: str, sim_dir: str, menagerie_dir: str) -> None:
        _modules(sim_dir, menagerie_dir).load()
        import aloha_runner
        import aloha_tasks

        tasks = {t.name: t for t in aloha_tasks.TASKS}
        if task not in tasks:
            raise NavikVLAConfigError(f"unknown ALOHA task {task!r}; choose from {sorted(tasks)}")
        self._task, self.env = tasks[task], aloha_runner.AlohaEnv()
        self.model, self.data, self.substeps = self.env.m, self.env.d, aloha_tasks.SUBSTEPS
        # velocity address of every actuated joint, in the order of env.state()
        joint_of = {self.model.jnt_qposadr[j]: j for j in range(self.model.njnt)}
        self._dofs = [self.model.jnt_dofadr[joint_of[q]] for q in self.env.qpos_idx]
        self._sites = [self.model.site(f"{side}/gripper").id for side in ("left", "right")]

    @classmethod
    def task_names(cls, sim_dir: str, menagerie_dir: str) -> list[str]:
        _modules(sim_dir, menagerie_dir).load()
        import aloha_tasks

        return [task.name for task in aloha_tasks.TASKS]

    def reset(self, rng: np.random.Generator) -> None:
        self._scene = self._task.scene(rng)
        self.env.setup(self._scene, rng)
        self._start_height = float(self.env.bar_pos()[2])
        self._info = {"max_z": self._start_height}

    def _after_step(self) -> None:
        self._info["max_z"] = max(self._info["max_z"], float(self.env.bar_pos()[2]))

    @property
    def gripper_actuators(self) -> list[int]:
        return [self.model.actuator(f"{side}/gripper").id for side in ("left", "right")]

    def joint_positions(self) -> np.ndarray:
        return self.env.state()

    def joint_velocities(self) -> np.ndarray:
        return self.data.qvel[self._dofs]

    def object_pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q, v = self.env.bar_q, self.env.bar_v
        return self.data.qpos[q : q + 3], self.data.qpos[q + 3 : q + 7], self.data.qvel[v : v + 3]

    def goal(self) -> np.ndarray:
        return np.array([self._scene.cx1, self._scene.y1, self._scene.z1])

    def hands(self) -> np.ndarray:
        return self.data.site_xpos[self._sites]

    def grasp_points(self) -> np.ndarray:
        # the bar's long axis is its body x axis; the left arm stands at -x
        axis = self.data.xmat[self.env.bar_body].reshape(3, 3)[:, 0]
        offset = (self._scene.hx - GRASP_INSET) * axis
        centre = self.env.bar_pos()
        return np.stack([centre - offset, centre + offset])

    def success(self) -> bool:
        return bool(self._task.success(self.env, self._scene, self._info))


TASK_SCENES.register_module(name="aloha")(AlohaTaskScene)
