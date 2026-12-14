"""One task of one robot: its physics, its object, its goal and its success test."""

from __future__ import annotations

from abc import ABC, abstractmethod

import mujoco
import numpy as np


class TaskScene(ABC):
    """Wraps the generator's environment for one task. Subclasses set ``model``, ``data`` and
    ``substeps`` in ``__init__`` and fill in the task-specific parts below.

    The observation is the same for every robot: joint positions and velocities, the object's
    position, orientation and velocity, both hands, the goal, and the two offsets that matter
    (object to goal, each hand to its grasp point).
    """

    model: mujoco.MjModel
    data: mujoco.MjData
    substeps: int

    @classmethod
    @abstractmethod
    def task_names(cls, sim_dir: str, menagerie_dir: str) -> list[str]:
        """Every task of this robot."""

    @abstractmethod
    def reset(self, rng: np.random.Generator) -> None:
        """Draw a scene from ``rng`` and settle the physics."""

    @property
    @abstractmethod
    def gripper_actuators(self) -> list[int]:
        """Actuators commanded absolutely (open .. closed) instead of by increments."""

    @abstractmethod
    def joint_positions(self) -> np.ndarray:
        """Positions of the actuated joints."""

    @abstractmethod
    def joint_velocities(self) -> np.ndarray:
        """Velocities of the actuated joints."""

    @abstractmethod
    def object_pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(position [3], quaternion [4], linear velocity [3])`` of the object."""

    @abstractmethod
    def goal(self) -> np.ndarray:
        """Where the object's centre should end, ``[3]``."""

    @abstractmethod
    def hands(self) -> np.ndarray:
        """Left and right hand positions ``[2, 3]``."""

    @abstractmethod
    def grasp_points(self) -> np.ndarray:
        """Where the left and right hand should hold the object ``[2, 3]``."""

    @abstractmethod
    def success(self) -> bool:
        """The generator's own success test for this task."""

    def start_height(self) -> float:
        """Height of the object after the last reset."""
        return self._start_height

    def step(self, controls: np.ndarray) -> None:
        """Hold ``controls`` for one frame (1/15 s) of physics."""
        self.data.ctrl[:] = controls
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        self._after_step()

    def _after_step(self) -> None:
        """Bookkeeping some success tests need (for example the highest point reached)."""

    def observation(self) -> np.ndarray:
        position, quaternion, velocity = self.object_pose()
        hands, goal = self.hands(), self.goal()
        return np.concatenate(
            [
                self.joint_positions(),
                self.joint_velocities(),
                position,
                quaternion,
                velocity,
                hands.ravel(),
                goal,
                goal - position,
                (self.grasp_points() - hands).ravel(),
            ]
        ).astype(np.float64)
