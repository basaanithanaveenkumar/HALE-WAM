"""What the replay needs to know about one robot's dataset generator."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from Navik_VLA.evaluation.rollout.sim_backend import SimBackend


class ReplayRobot(ABC):
    """Wraps the generator of one robot. The generator names an episode's random generator
    ``default_rng([seed, episode, attempt])`` and retries failed attempts, so an episode is
    found again by trying attempts until the expert reproduces the recorded joint states.

    Args:
        backend: the robot's simulator backend (gives the generator's environment and modules).
    """

    #: dataset camera key -> simulator camera name, every camera of the scene
    cameras: dict[str, str]
    robot_type: str
    max_attempts: int

    def __init__(self, backend: SimBackend) -> None:
        self.backend = backend
        self.env = backend.env

    @property
    def model(self):
        return self.env.m

    @property
    def data(self):
        return self.env.d

    @property
    @abstractmethod
    def fps(self) -> int:
        """Frames per second of the episodes."""

    @abstractmethod
    def task_for(self, episode: int):
        """The generator's task of episode ``episode`` (episodes cycle through the tasks)."""

    @abstractmethod
    def run(self, task, rng: np.random.Generator, render: bool) -> dict | None:
        """One expert episode, as the generator records it, or ``None`` when the expert fails."""

    @abstractmethod
    def joint_names(self) -> list[str]:
        """The actuated joints, in the order of the state and action vectors."""

    @abstractmethod
    def writer(self):
        """The generator's LeRobot writer module."""
