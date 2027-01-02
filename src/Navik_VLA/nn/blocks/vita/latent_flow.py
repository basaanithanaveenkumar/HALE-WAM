"""Flow matching between the source latent ``z0`` and the action latent ``z1``."""

from __future__ import annotations

from collections.abc import Callable

import torch

from Navik_VLA.core.exceptions import NavikVLAConfigError

#: ``velocity(latent [B, Z], timestep [B]) -> [B, Z]``
Velocity = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class LatentFlow:
    """The path, the training weight and the Euler sampler of the released action scheduler.

    Direction: the paper counts time from 0 at the source to 1 at the target. The code, and this
    class, count a noise level ``sigma`` from 1 at the source ``z0`` down to 0 at the target
    ``z1``. The velocity therefore points from ``z1`` to ``z0`` and every step is negative.
    The network receives ``timestep = sigma * num_train_timesteps``.

    Args:
        num_train_timesteps: scale of the timestep given to the network.

    Raises:
        NavikVLAConfigError: for a non-positive scale.
    """

    def __init__(self, num_train_timesteps: int = 1000) -> None:
        if num_train_timesteps <= 0:
            raise NavikVLAConfigError(
                f"num_train_timesteps must be positive, got {num_train_timesteps}"
            )
        self.num_train_timesteps = num_train_timesteps
        # Offset and scale of the training weight, so that it averages 1 over the schedule.
        grid = self._bell(
            torch.linspace(1.0, 0.0, num_train_timesteps + 1, dtype=torch.float64)[:-1]
        )
        self._floor = float(grid.min())
        self._mean = float((grid - grid.min()).mean())

    @staticmethod
    def _bell(sigma: torch.Tensor) -> torch.Tensor:
        return torch.exp(-2.0 * (sigma - 0.5) ** 2)

    def training_weight(self, sigma: torch.Tensor) -> torch.Tensor:
        """Loss weight ``[B]`` of noise levels ``sigma [B]``: most in the middle of the path."""
        return (self._bell(sigma.float()) - self._floor) / (self._mean + 1e-10)

    @staticmethod
    def interpolate(
        source: torch.Tensor, target: torch.Tensor, sigma: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The point ``z_sigma [B, Z]`` on the straight path and the velocity ``[B, Z]`` along it."""
        level = sigma[:, None]  # [B, 1]
        return (1.0 - level) * target + level * source, source - target

    def rollout(self, velocity: Velocity, source: torch.Tensor, steps: int) -> torch.Tensor:
        """Walk from ``source [B, Z]`` (sigma 1) to sigma 0 in ``steps`` equal Euler steps.

        Gradients flow through every step, which Flow Latent Alignment needs.

        Raises:
            NavikVLAConfigError: when ``steps`` is not positive.
        """
        if steps < 1:
            raise NavikVLAConfigError(f"the rollout needs at least 1 step, got {steps}")
        levels = torch.linspace(1.0, 0.0, steps + 1, device=source.device)  # [steps + 1]
        latent = source  # [B, Z]
        for k in range(steps):
            timestep = (levels[k] * self.num_train_timesteps).expand(source.shape[0])  # [B]
            delta = levels[k + 1] - levels[k]  # negative
            latent = latent + delta * velocity(latent, timestep)  # [B, Z]
        return latent
