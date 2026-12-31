"""One simulated episode."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Episode:
    """Transitions of one episode of ``T`` steps.

    Attributes:
        obs: ``[T, O]`` observations the actions were chosen from.
        last_obs: ``[O]`` observation after the final step.
        act: ``[T, A]`` actions.
        log_prob: ``[T]`` log probability of each action when it was sampled.
        reward: ``[T]`` rewards.
        terminated: True when the task ended (success or drop), False when time ran out.
        extras: optional per-step flow metadata (e.g. denoising chains or base noise).
    """

    obs: np.ndarray
    last_obs: np.ndarray
    act: np.ndarray
    log_prob: np.ndarray
    reward: np.ndarray
    terminated: bool
    extras: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        """Whether the episode ended with the reward."""
        return bool(self.reward[-1] > 0)
