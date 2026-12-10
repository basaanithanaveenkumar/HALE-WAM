"""The simulator interface the rollout evaluator drives."""

from __future__ import annotations

import os
import sys
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from hale_core.registry import NamedRegistry

from Halo_VLA.exceptions import HaloVLAConfigError

#: robot name -> :class:`SimBackend` subclass.
SIM_BACKENDS = NamedRegistry("simulator backend")


class SimBackend(ABC):
    """One robot's tasks. Subclasses wrap the dataset generator's environment code.

    The generator code is not part of this package: it ships with the dataset, in
    ``code_and_configs.zip``. ``sim_dir`` is the folder holding its ``.py`` files and
    ``menagerie_dir`` a ``mujoco_menagerie`` checkout with the robot model.
    """

    fps: int = 15
    #: simulator and robot, as shown in videos
    display_name: str
    #: the scripted expert's commands ``[T, D]`` on the scene of the last reset
    expert_actions: np.ndarray
    #: environment variable the generator reads, and the scene inside mujoco_menagerie
    scene_variable: str
    scene_file: str

    def __init__(self, sim_dir: str | Path, menagerie_dir: str | Path) -> None:
        sim_dir, menagerie_dir = Path(sim_dir).resolve(), Path(menagerie_dir).resolve()
        scene = menagerie_dir / self.scene_file
        for path in (sim_dir, scene):
            if not path.exists():
                raise HaloVLAConfigError(f"simulator file not found: {path}")
        os.environ[self.scene_variable] = str(scene)  # read by the generator modules at import
        if str(sim_dir) not in sys.path:
            sys.path.insert(0, str(sim_dir))
        self.success_info: dict = {}

    @property
    def physics(self) -> tuple:
        """The live MuJoCo ``(model, data)``, for cameras other than the policy's."""
        return self._env.m, self._env.d

    @property
    @abstractmethod
    def task_names(self) -> list[str]:
        """Every task family of this robot."""

    @abstractmethod
    def reset(self, task: str, seed: tuple[int, ...]) -> tuple[str, int] | None:
        """Set up a scene the scripted expert can solve.

        Returns:
            ``(instruction, expert_episode_length)``, or ``None`` if the expert fails on this
            seed (such scenes never appear in the data, so they are not evaluated).
        """

    @abstractmethod
    def frame(self) -> np.ndarray:
        """The training camera's view, ``uint8 [H, W, 3]``."""

    @abstractmethod
    def state(self) -> np.ndarray:
        """Joint positions ``[D]``."""

    @abstractmethod
    def step(self, action: np.ndarray) -> None:
        """Apply absolute joint targets ``[D]`` for one frame (1 / fps seconds)."""

    @abstractmethod
    def success(self) -> bool:
        """Whether the task's own success test holds now."""
