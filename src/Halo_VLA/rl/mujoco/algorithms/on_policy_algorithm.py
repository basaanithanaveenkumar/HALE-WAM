"""The interface between the trainer and an algorithm."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Literal

import torch

from Halo_VLA.rl.mujoco.algorithms.algorithm_config import AlgorithmConfig
from Halo_VLA.rl.mujoco.networks.gaussian_policy import GaussianPolicy
from Halo_VLA.rl.mujoco.networks.value_network import ValueNetwork
from Halo_VLA.rl.mujoco.rollout.episode import Episode
from Halo_VLA.rl.mujoco.rollout.rollout_batch import RolloutBatch


class OnPolicyAlgorithm(ABC):
    """Turns freshly collected experience into one policy update.

    Class attributes:
        config_class: validates the ``algorithm`` section of the run config.
        collection: ``"steps"`` for fixed-length rollouts (:class:`RolloutBatch`),
            ``"episodes"`` for whole episodes from chosen seeds (``list[Episode]``).
    """

    config_class: ClassVar[type[AlgorithmConfig]]
    collection: ClassVar[Literal["steps", "episodes"]] = "steps"

    def __init__(
        self,
        config: AlgorithmConfig,
        policy: GaussianPolicy,
        value: ValueNetwork | None,
        device: torch.device,
    ) -> None:
        self.config, self.policy, self.value, self.device = config, policy, value, device

    @classmethod
    def needs_value(cls, config: AlgorithmConfig) -> bool:
        """Whether the trainer should build a value network."""
        return True

    @property
    def steps_per_env(self) -> int:
        """``T`` of every rollout (``collection == "steps"``)."""
        raise NotImplementedError(f"{type(self).__name__} collects whole episodes")

    def episode_seeds(self, first_seed: int) -> list[int]:
        """Reset seeds of the next batch of episodes (``collection == "episodes"``).

        Seeds ``first_seed, first_seed + 1, ...`` are unused so far.
        """
        raise NotImplementedError(f"{type(self).__name__} collects fixed-length rollouts")

    @property
    @abstractmethod
    def optimizers(self) -> list[torch.optim.Optimizer]:
        """Every optimizer, so the trainer can schedule and checkpoint them."""

    @abstractmethod
    def update(self, batch: RolloutBatch | list[Episode]) -> dict[str, float]:
        """Learn from ``batch``; returns numbers worth logging."""

    def state_dict(self) -> dict:
        return {"optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, state: dict) -> None:
        for optimizer, saved in zip(self.optimizers, state["optimizers"], strict=True):
            optimizer.load_state_dict(saved)
