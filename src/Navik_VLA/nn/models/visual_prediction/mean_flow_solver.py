"""Single-modality MeanFlow target, loss, and Euler trajectory helpers."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from Navik_VLA.core.exceptions import NavikVLAConfigError

VelocityFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


class MeanFlowSolver:
    """Stateless single-modality MeanFlow target, loss, and sampling solver."""

    @staticmethod
    def target(
        velocity_fn: VelocityFn,
        z_r: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Compute training target ``v + (t - r) du/dr`` without gradients."""
        if not bool((t > r).any()):
            return v.detach()
        # Use math SDPA and fp32 because fused kernels lack forward-mode JVP.
        with torch.no_grad(), torch.autocast(z_r.device.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
            _, du_dr = torch.func.jvp(
                lambda z, start: velocity_fn(z, start, t),
                (z_r.float(), r.float()),
                (v.float(), torch.ones_like(r, dtype=torch.float32)),
            )  # [B, ...]
        length = (t - r).view(-1, *[1] * (z_r.dim() - 1))  # [B, 1, ...]
        return (v + length * du_dr).detach()  # [B, ...]

    @classmethod
    def loss(
        cls,
        flow,
        velocity_fn: VelocityFn,
        x1: torch.Tensor,
        channel_weights: torch.Tensor | None = None,
        *,
        x_prior: torch.Tensor | None = None,
        prior_std: float = 1.0,
        step: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute adaptive-weighted MeanFlow training loss for a batch ``x1 [B, C, ...]``."""
        batch = x1.shape[0]
        x0 = flow.draw_initial_noise(
            tuple(x1.shape), x1.device, x1.dtype, x_prior=x_prior, prior_std=prior_std
        )  # [B, ...]
        r, t = flow.sample_times(batch, x1.device, ratio_override=flow.effective_ratio(step))
        start = r.view(-1, *[1] * (x1.dim() - 1))  # [B, 1, ...]
        z_r = (1.0 - start) * x0 + start * x1  # [B, ...]
        v = x1 - x0  # [B, ...]
        prediction = velocity_fn(z_r, r, t)  # [B, ...]
        target = cls.target(velocity_fn, z_r, r, t, v)  # [B, ...]
        raw_sq = (prediction.float() - target.float()).pow(2)  # [B, C, ...]
        per_channel_mse = (
            raw_sq.flatten(2).mean(dim=2).mean(dim=0).detach()
            if raw_sq.dim() >= 3
            else raw_sq.mean(dim=0).detach()
        )
        squared = (
            raw_sq * channel_weights.view(1, -1, *[1] * (raw_sq.dim() - 2)).to(raw_sq.device)
            if channel_weights is not None
            else raw_sq
        )
        error = squared.flatten(1).mean(dim=1)  # [B]
        weight = (error.detach() + flow.adaptive_eps).pow(-flow.adaptive_power)  # [B]
        return {
            "loss": (weight * error).mean(),
            "mse": error.mean().detach(),
            "per_channel_mse": per_channel_mse,
            "prediction": prediction,
            "z_r": z_r,
            "r": r,
            "t": t,
        }

    @staticmethod
    @torch.no_grad()
    def trajectory(
        velocity_fn: VelocityFn, noise: torch.Tensor, steps: int
    ) -> list[tuple[float, torch.Tensor]]:
        """Walk from ``noise`` to data in ``steps`` equal intervals."""
        if steps < 1:
            raise NavikVLAConfigError(f"sampling needs at least 1 step, got {steps}")
        times = torch.linspace(0.0, 1.0, steps + 1, device=noise.device)  # [steps + 1]
        x = noise  # [B, ...]
        path = [(0.0, x)]
        for k in range(steps):
            r = times[k].expand(noise.shape[0])  # [B]
            t = times[k + 1].expand(noise.shape[0])  # [B]
            x = x + (times[k + 1] - times[k]) * velocity_fn(x, r, t)  # [B, ...]
            path.append((float(times[k + 1]), x))
        return path
