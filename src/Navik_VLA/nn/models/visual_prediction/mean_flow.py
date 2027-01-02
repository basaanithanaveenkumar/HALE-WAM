"""MeanFlow (Geng et al., 2025, arXiv:2505.13447): learn the *average* velocity of a flow.

Learns ``u(z_r, r, t) = (z_t - z_r) / (t - r)`` along ``z_t = (1 - t) x0 + t x1`` using the
JVP identity ``u = v + (t - r) du/dr`` (where ``r = t`` recovers plain flow matching).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.nn.models.visual_prediction.mean_flow_pair_solver import MeanFlowPairSolver
from Navik_VLA.nn.models.visual_prediction.mean_flow_solver import MeanFlowSolver

#: ``u(z, r, t) -> average velocity``; ``z [B, ...]``, ``r, t [B]``.
VelocityFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
#: Joint ``u(z_spatial, z_dino, r, t) -> (u_spatial, u_dino)``.
PairVelocityFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]


class MeanFlow:
    """Time sampling, training loss, and sampler of MeanFlow (stateless, no weights)."""

    def __init__(
        self,
        ratio: float = 0.25,
        time_mean: float = -0.4,
        time_std: float = 1.0,
        adaptive_power: float = 0.5,
        adaptive_eps: float = 1e-3,
        warmup_steps: int = 0,
    ) -> None:
        if not 0.0 <= ratio <= 1.0:
            raise NavikVLAConfigError(f"meanflow_ratio must be in [0, 1], got {ratio}")
        if time_std <= 0 or adaptive_eps <= 0 or adaptive_power < 0 or warmup_steps < 0:
            raise NavikVLAConfigError("meanflow needs time_std > 0, adaptive_eps > 0, adaptive_power >= 0, warmup_steps >= 0")
        self.ratio = ratio
        self.time_mean = time_mean
        self.time_std = time_std
        self.adaptive_power = adaptive_power
        self.adaptive_eps = adaptive_eps
        self.warmup_steps = int(warmup_steps)

    @classmethod
    def from_config(cls, config: Any) -> MeanFlow:
        """Read the ``meanflow_*`` fields of a ``NavikVLMConfig``."""
        return cls(
            ratio=config.meanflow_ratio,
            time_mean=config.meanflow_time_mean,
            time_std=config.meanflow_time_std,
            adaptive_power=config.meanflow_adaptive_power,
            adaptive_eps=config.meanflow_adaptive_eps,
            warmup_steps=int(getattr(config, "meanflow_warmup_steps", 0)),
        )

    def effective_ratio(self, step: int | None = None) -> float:
        """Linearly ramp interval fraction from 0 to ``self.ratio`` over ``warmup_steps``."""
        if self.warmup_steps <= 0 or step is None:
            return self.ratio
        scale = min(1.0, max(0.0, float(step) / float(self.warmup_steps)))
        return self.ratio * scale

    @staticmethod
    def draw_initial_noise(
        shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        *,
        x_prior: torch.Tensor | None = None,
        prior_std: float = 1.0,
    ) -> torch.Tensor:
        """Draw ``x_0 = x_prior + prior_std * eps`` (or standard ``eps`` when ``x_prior is None``)."""
        eps = torch.randn(shape, device=device, dtype=dtype)
        if x_prior is None:
            return eps
        return x_prior.to(device=device, dtype=dtype) + float(prior_std) * eps

    def sample_times(
        self, batch: int, device: torch.device, *, ratio_override: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Interval ends ``r <= t``, both ``[B]`` in ``(0, 1)``."""
        # 1. Two logit-normal draws per sample: a sigmoid of a shifted, scaled normal.
        draws = torch.randn(batch, 2, device=device) * self.time_std + self.time_mean  # [B, 2]
        times = torch.sigmoid(draws)  # [B, 2]
        # 2. Choose which samples train an interval; the others train a single instant.
        ratio = self.ratio if ratio_override is None else float(ratio_override)
        interval = torch.rand(batch, device=device) < ratio  # [B]
        # 3. An interval runs from the smaller draw to the larger one. An instant uses one draw
        #    on its own, so its time keeps the plain logit-normal distribution.
        r = torch.where(interval, times.min(dim=1).values, times[:, 0])  # [B]
        t = torch.where(interval, times.max(dim=1).values, times[:, 0])  # [B]
        return r, t

    @staticmethod
    def target(
        velocity_fn: VelocityFn,
        z_r: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """The training target ``v + (t - r) du/dr``, without gradients."""
        return MeanFlowSolver.target(velocity_fn, z_r, r, t, v)

    def loss(
        self,
        velocity_fn: VelocityFn,
        x1: torch.Tensor,
        channel_weights: torch.Tensor | None = None,
        *,
        x_prior: torch.Tensor | None = None,
        prior_std: float = 1.0,
        step: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """MeanFlow training loss returning ``loss``, ``mse``, ``prediction``, ``z_r``, ``r``, ``t``."""
        return MeanFlowSolver.loss(
            self, velocity_fn, x1, channel_weights, x_prior=x_prior, prior_std=prior_std, step=step
        )

    @staticmethod
    @torch.no_grad()
    def trajectory(velocity_fn: VelocityFn, noise: torch.Tensor, steps: int) -> list[tuple[float, torch.Tensor]]:
        """Walk from noise to data in ``steps`` equal intervals."""
        return MeanFlowSolver.trajectory(velocity_fn, noise, steps)

    def sample(self, velocity_fn: VelocityFn, noise: torch.Tensor, steps: int = 1) -> torch.Tensor:
        """Data ``[B, ...]`` generated from ``noise [B, ...]`` in ``steps`` network evaluations."""
        return self.trajectory(velocity_fn, noise, steps)[-1][1]

    @staticmethod
    def target_pair(
        velocity_fn: PairVelocityFn,
        z_spatial: torch.Tensor,
        z_dino: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        v_spatial: torch.Tensor,
        v_dino: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Joint MeanFlow target ``(v_spatial + (t-r) du_s/dr, v_dino + (t-r) du_d/dr)``."""
        return MeanFlowPairSolver.target_pair(velocity_fn, z_spatial, z_dino, r, t, v_spatial, v_dino)

    def loss_pair(
        self,
        velocity_fn: PairVelocityFn,
        x1_spatial: torch.Tensor,
        x1_dino: torch.Tensor,
        channel_weights: torch.Tensor | None = None,
        dino_weight: float = 1.0,
        *,
        x_prior: torch.Tensor | None = None,
        prior_std: float = 1.0,
        step: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Joint MeanFlow training loss over spatial ``x1_spatial`` and DINOv2 ``x1_dino``."""
        return MeanFlowPairSolver.loss_pair(
            self,
            velocity_fn,
            x1_spatial,
            x1_dino,
            channel_weights,
            dino_weight=dino_weight,
            x_prior=x_prior,
            prior_std=prior_std,
            step=step,
        )

    @staticmethod
    @torch.no_grad()
    def trajectory_pair(
        velocity_fn: PairVelocityFn,
        noise_spatial: torch.Tensor,
        noise_dino: torch.Tensor,
        steps: int,
    ) -> list[tuple[float, torch.Tensor]]:
        """Jointly integrate ``(noise_spatial, noise_dino)`` and keep every spatial intermediate."""
        return MeanFlowPairSolver.trajectory_pair(velocity_fn, noise_spatial, noise_dino, steps)

    @staticmethod
    @torch.no_grad()
    def sample_pair(
        velocity_fn: PairVelocityFn,
        noise_spatial: torch.Tensor,
        noise_dino: torch.Tensor,
        steps: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Jointly integrate ``(noise_spatial, noise_dino)`` over ``steps`` Euler intervals."""
        return MeanFlowPairSolver.sample_pair(velocity_fn, noise_spatial, noise_dino, steps)
