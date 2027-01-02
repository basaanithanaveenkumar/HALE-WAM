"""Joint spatial + DINOv2 MeanFlow target, loss, and sampling helpers."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from Navik_VLA.core.exceptions import NavikVLAConfigError

PairVelocityFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]


class MeanFlowPairSolver:
    """Stateless joint spatial + DINOv2 MeanFlow training and sampling solver."""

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
        """Compute joint MeanFlow target ``(v_s + (t-r) du_s/dr, v_d + (t-r) du_d/dr)``."""
        if not bool((t > r).any()):
            return v_spatial.detach(), v_dino.detach()
        with torch.no_grad(), torch.autocast(z_spatial.device.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
            _, (du_s, du_d) = torch.func.jvp(
                lambda zs, zd, start: velocity_fn(zs, zd, start, t),
                (z_spatial.float(), z_dino.float(), r.float()),
                (v_spatial.float(), v_dino.float(), torch.ones_like(r, dtype=torch.float32)),
            )
        len_s = (t - r).view(-1, *[1] * (z_spatial.dim() - 1))  # [B, 1, ...]
        len_d = (t - r).view(-1, *[1] * (z_dino.dim() - 1))  # [B, 1, ...]
        return (v_spatial + len_s * du_s).detach(), (v_dino + len_d * du_d).detach()

    @classmethod
    def loss_pair(
        cls,
        flow,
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
        """Compute joint MeanFlow loss over spatial ``x1_spatial`` and DINOv2 ``x1_dino``."""
        batch = x1_spatial.shape[0]
        x0_s = flow.draw_initial_noise(
            tuple(x1_spatial.shape), x1_spatial.device, x1_spatial.dtype,
            x_prior=x_prior, prior_std=prior_std,
        )  # [B, C, H, W]
        x0_d = torch.randn_like(x1_dino)  # [B, N, D]
        r, t = flow.sample_times(batch, x1_spatial.device, ratio_override=flow.effective_ratio(step))
        start_s = r.view(-1, *[1] * (x1_spatial.dim() - 1))  # [B, 1, ...]
        start_d = r.view(-1, *[1] * (x1_dino.dim() - 1))  # [B, 1, ...]
        z_r_s = (1.0 - start_s) * x0_s + start_s * x1_spatial  # [B, C, H, W]
        z_r_d = (1.0 - start_d) * x0_d + start_d * x1_dino  # [B, N, D]
        v_s = x1_spatial - x0_s  # [B, C, H, W]
        v_d = x1_dino - x0_d  # [B, N, D]
        pred_s, pred_d = velocity_fn(z_r_s, z_r_d, r, t)
        tgt_s, tgt_d = cls.target_pair(velocity_fn, z_r_s, z_r_d, r, t, v_s, v_d)
        raw_sq_s = (pred_s.float() - tgt_s.float()).pow(2)  # [B, C, H, W]
        per_channel_mse = (
            raw_sq_s.flatten(2).mean(dim=2).mean(dim=0).detach()
            if raw_sq_s.dim() >= 3
            else raw_sq_s.mean(dim=0).detach()
        )
        sq_s = (
            raw_sq_s * channel_weights.view(1, -1, *[1] * (raw_sq_s.dim() - 2)).to(raw_sq_s.device)
            if channel_weights is not None
            else raw_sq_s
        )
        err_s = sq_s.flatten(1).mean(dim=1)  # [B]
        err_d = (pred_d.float() - tgt_d.float()).pow(2).flatten(1).mean(dim=1)  # [B]
        # Separate adaptive weights per modality keep DINO variance from muting RGB/depth grads.
        w_s = (err_s.detach() + flow.adaptive_eps).pow(-flow.adaptive_power)  # [B]
        w_d = (err_d.detach() + flow.adaptive_eps).pow(-flow.adaptive_power)  # [B]
        return {
            "loss": (w_s * err_s + float(dino_weight) * w_d * err_d).mean(),
            "mse": err_s.mean().detach(),
            "per_channel_mse": per_channel_mse,
            "dino_mse": err_d.mean().detach(),
            "prediction": pred_s,
            "prediction_dino": pred_d,
            "z_r": z_r_s,
            "r": r,
            "t": t,
        }

    @staticmethod
    @torch.no_grad()
    def trajectory_pair(
        velocity_fn: PairVelocityFn,
        noise_spatial: torch.Tensor,
        noise_dino: torch.Tensor,
        steps: int,
    ) -> list[tuple[float, torch.Tensor]]:
        """Jointly integrate ``(noise_spatial, noise_dino)`` keeping spatial intermediates."""
        if steps < 1:
            raise NavikVLAConfigError(f"sampling needs at least 1 step, got {steps}")
        times = torch.linspace(0.0, 1.0, steps + 1, device=noise_spatial.device)
        xs, xd = noise_spatial, noise_dino
        path = [(0.0, xs)]
        for k in range(steps):
            r = times[k].expand(xs.shape[0])  # [B]
            t = times[k + 1].expand(xs.shape[0])  # [B]
            dt = times[k + 1] - times[k]
            vs, vd = velocity_fn(xs, xd, r, t)
            xs = xs + dt * vs  # [B, C, H, W]
            xd = xd + dt * vd  # [B, N, D]
            path.append((float(times[k + 1]), xs))
        return path

    @staticmethod
    @torch.no_grad()
    def sample_pair(
        velocity_fn: PairVelocityFn,
        noise_spatial: torch.Tensor,
        noise_dino: torch.Tensor,
        steps: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Jointly integrate ``(noise_spatial, noise_dino)`` over ``steps`` Euler intervals."""
        if steps < 1:
            raise NavikVLAConfigError(f"sampling needs at least 1 step, got {steps}")
        times = torch.linspace(0.0, 1.0, steps + 1, device=noise_spatial.device)
        xs, xd = noise_spatial, noise_dino
        for k in range(steps):
            r = times[k].expand(xs.shape[0])  # [B]
            t = times[k + 1].expand(xs.shape[0])  # [B]
            dt = times[k + 1] - times[k]
            vs, vd = velocity_fn(xs, xd, r, t)
            xs = xs + dt * vs  # [B, C, H, W]
            xd = xd + dt * vd  # [B, N, D]
        return xs, xd
