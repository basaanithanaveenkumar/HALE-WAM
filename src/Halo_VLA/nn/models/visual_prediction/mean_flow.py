"""MeanFlow (Geng et al., 2025, arXiv:2505.13447): learn the *average* velocity of a flow.

Time runs from noise at ``t = 0`` to data at ``t = 1`` along ``z_t = (1 - t) x0 + t x1``, whose
velocity is ``v = x1 - x0``.

Flow matching learns the velocity at one instant, so sampling needs many small steps. MeanFlow
learns the average velocity over an interval ``[r, t]``, written for the point ``z_r`` at its
start::

    u(z_r, r, t) = (z_t - z_r) / (t - r)        so that        z_t = z_r + (t - r) u(z_r, r, t)

With ``r = 0`` and ``t = 1`` this jumps from noise to data in one step.

``u`` cannot be measured directly, but differentiating ``(t - r) u`` with respect to ``r``
(``t`` fixed) gives an identity the network can be trained on::

    u = v + (t - r) du/dr,      du/dr = v . du/dz + du/dr (partial)

The total derivative ``du/dr`` is one forward-mode derivative (JVP) of the network along the
direction ``(dz, dr, dt) = (v, 1, 0)``. When ``r = t`` the identity reads ``u = v``: ordinary
flow matching.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from Halo_VLA.core.exceptions import HaloVLAConfigError

#: ``u(z, r, t) -> average velocity``; ``z [B, ...]``, ``r, t [B]``.
VelocityFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
#: Joint ``u(z_spatial, z_dino, r, t) -> (u_spatial, u_dino)``.
PairVelocityFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]


class MeanFlow:
    """Time sampling, training loss and sampler of MeanFlow. It has no weights.

    Args:
        ratio: share of training samples with ``r < t``. The others use ``r = t``, which is plain
            flow matching and anchors the instantaneous velocity.
        time_mean: mean of the normal draw behind the logit-normal times. Positive values put
            more times near the data end (``t = 1``).
        time_std: standard deviation of that draw. It has to be broad enough to train times near
            0: sampling starts there, and a narrow distribution gave clearly worse frames.
        adaptive_power: per-sample loss weight ``1 / (error + eps) ** power``, which damps samples
            with large errors (the paper uses 1). 0 gives the plain mean-squared error.
        adaptive_eps: keeps that weight finite when the error is near zero.

    Raises:
        HaloVLAConfigError: for settings outside their valid range.
    """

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
            raise HaloVLAConfigError(f"meanflow_ratio must be in [0, 1], got {ratio}")
        if time_std <= 0 or adaptive_eps <= 0 or adaptive_power < 0 or warmup_steps < 0:
            raise HaloVLAConfigError("meanflow needs time_std > 0, adaptive_eps > 0, adaptive_power >= 0, warmup_steps >= 0")
        self.ratio = ratio
        self.time_mean = time_mean
        self.time_std = time_std
        self.adaptive_power = adaptive_power
        self.adaptive_eps = adaptive_eps
        self.warmup_steps = int(warmup_steps)

    @classmethod
    def from_config(cls, config: Any) -> MeanFlow:
        """Read the ``meanflow_*`` fields of a ``HaloVLMConfig``."""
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
        """The training target ``v + (t - r) du/dr``, without gradients.

        Args:
            velocity_fn: the network ``u(z, r, t)``.
            z_r: ``[B, ...]`` points at time ``r``.
            r, t: ``[B]`` interval ends.
            v: ``[B, ...]`` velocity of the straight path, ``x1 - x0``.
        """
        # 1. Without any real interval the target is simply the velocity.
        if not bool((t > r).any()):
            return v.detach()
        # 2. du/dr along the path: move z with v, r with 1, keep t fixed. Computed in full
        #    precision, because a derivative loses too many bits under mixed precision.
        #    The fused attention kernels have no forward-mode derivative, so this one call uses
        #    the plain (math) attention; it runs without gradients, so nothing is stored.
        with torch.no_grad(), torch.autocast(z_r.device.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
            _, du_dr = torch.func.jvp(
                lambda z, start: velocity_fn(z, start, t),
                (z_r.float(), r.float()),
                (v.float(), torch.ones_like(r, dtype=torch.float32)),
            )  # [B, ...]
        # 3. The identity. For r = t the second term vanishes.
        length = (t - r).view(-1, *[1] * (z_r.dim() - 1))  # [B, 1, ...]
        return (v + length * du_dr).detach()  # [B, ...]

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
        """MeanFlow training loss for a batch of data.

        Args:
            velocity_fn: the network ``u(z, r, t)``.
            x1: ``[B, C, ...]`` data.
            channel_weights: ``[C]`` weight of each channel's squared error (mean 1 keeps the
                scale of the plain loss); ``None`` weighs all channels equally.
            x_prior: optional spatial bridge prior ``mu_prior``; when set, ``x0 = x_prior + prior_std * eps``.
            prior_std: noise scale around ``x_prior``.
            step: optional training step used to ramp ``meanflow_ratio`` during warmup.

        Returns:
            ``loss`` (what to back-propagate), ``mse`` (unweighted, for logging), and the
            ``prediction`` with its ``z_r``, ``r`` and ``t`` for further losses.
        """
        batch = x1.shape[0]
        # 1. Noise (or Gaussian-perturbed bridge prior), interval, and z_r on the straight path.
        x0 = self.draw_initial_noise(
            tuple(x1.shape), x1.device, x1.dtype, x_prior=x_prior, prior_std=prior_std
        )  # [B, ...]
        r, t = self.sample_times(batch, x1.device, ratio_override=self.effective_ratio(step))  # [B], [B]
        start = r.view(-1, *[1] * (x1.dim() - 1))  # [B, 1, ...]
        z_r = (1.0 - start) * x0 + start * x1  # [B, ...]
        v = x1 - x0  # [B, ...]
        # 2. What the network says, and what the identity says it should say.
        prediction = velocity_fn(z_r, r, t)  # [B, ...]
        target = self.target(velocity_fn, z_r, r, t, v)  # [B, ...]
        # 3. Squared error per sample.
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
        # 4. Optionally down-weight the samples with large errors. The weight takes no gradient.
        weight = (error.detach() + self.adaptive_eps).pow(-self.adaptive_power)  # [B]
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
    def trajectory(velocity_fn: VelocityFn, noise: torch.Tensor, steps: int) -> list[tuple[float, torch.Tensor]]:
        """Walk from noise to data in ``steps`` equal intervals.

        Args:
            velocity_fn: the network ``u(z, r, t)``.
            noise: ``[B, ...]`` starting points (``t = 0``).
            steps: network evaluations; 1 jumps straight to the data.

        Returns:
            ``steps + 1`` pairs ``(time, points [B, ...])``; the last one is the sample.

        Raises:
            HaloVLAConfigError: when ``steps`` is not positive.
        """
        if steps < 1:
            raise HaloVLAConfigError(f"sampling needs at least 1 step, got {steps}")
        times = torch.linspace(0.0, 1.0, steps + 1, device=noise.device)  # [steps + 1]
        x = noise  # [B, ...]
        path = [(0.0, x)]
        for k in range(steps):
            # 1. The interval of this step, the same for every sample.
            r = times[k].expand(noise.shape[0])  # [B]
            t = times[k + 1].expand(noise.shape[0])  # [B]
            # 2. Move by the average velocity times the interval length.
            x = x + (times[k + 1] - times[k]) * velocity_fn(x, r, t)  # [B, ...]
            path.append((float(times[k + 1]), x))
        return path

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
        if not bool((t > r).any()):
            return v_spatial.detach(), v_dino.detach()
        with torch.no_grad(), torch.autocast(z_spatial.device.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
            _, (du_s, du_d) = torch.func.jvp(
                lambda zs, zd, start: velocity_fn(zs, zd, start, t),
                (z_spatial.float(), z_dino.float(), r.float()),
                (v_spatial.float(), v_dino.float(), torch.ones_like(r, dtype=torch.float32)),
            )
        len_s = (t - r).view(-1, *[1] * (z_spatial.dim() - 1))
        len_d = (t - r).view(-1, *[1] * (z_dino.dim() - 1))
        return (v_spatial + len_s * du_s).detach(), (v_dino + len_d * du_d).detach()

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
        batch = x1_spatial.shape[0]
        x0_s = self.draw_initial_noise(
            tuple(x1_spatial.shape), x1_spatial.device, x1_spatial.dtype, x_prior=x_prior, prior_std=prior_std
        )
        x0_d = torch.randn_like(x1_dino)
        r, t = self.sample_times(batch, x1_spatial.device, ratio_override=self.effective_ratio(step))
        start_s = r.view(-1, *[1] * (x1_spatial.dim() - 1))
        start_d = r.view(-1, *[1] * (x1_dino.dim() - 1))
        z_r_s = (1.0 - start_s) * x0_s + start_s * x1_spatial
        z_r_d = (1.0 - start_d) * x0_d + start_d * x1_dino
        v_s = x1_spatial - x0_s
        v_d = x1_dino - x0_d
        pred_s, pred_d = velocity_fn(z_r_s, z_r_d, r, t)
        tgt_s, tgt_d = self.target_pair(velocity_fn, z_r_s, z_r_d, r, t, v_s, v_d)
        raw_sq_s = (pred_s.float() - tgt_s.float()).pow(2)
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
        err_s = sq_s.flatten(1).mean(dim=1)
        err_d = (pred_d.float() - tgt_d.float()).pow(2).flatten(1).mean(dim=1)
        # Separate adaptive weights per modality prevent DINO variance from suppressing RGB/depth gradients.
        w_s = (err_s.detach() + self.adaptive_eps).pow(-self.adaptive_power)
        w_d = (err_d.detach() + self.adaptive_eps).pow(-self.adaptive_power)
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
        """Jointly integrate ``(noise_spatial, noise_dino)`` and keep every spatial intermediate."""
        if steps < 1:
            raise HaloVLAConfigError(f"sampling needs at least 1 step, got {steps}")
        times = torch.linspace(0.0, 1.0, steps + 1, device=noise_spatial.device)
        xs, xd = noise_spatial, noise_dino
        path = [(0.0, xs)]
        for k in range(steps):
            r = times[k].expand(xs.shape[0])
            t = times[k + 1].expand(xs.shape[0])
            dt = times[k + 1] - times[k]
            vs, vd = velocity_fn(xs, xd, r, t)
            xs = xs + dt * vs
            xd = xd + dt * vd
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
            raise HaloVLAConfigError(f"sampling needs at least 1 step, got {steps}")
        times = torch.linspace(0.0, 1.0, steps + 1, device=noise_spatial.device)
        xs, xd = noise_spatial, noise_dino
        for k in range(steps):
            r = times[k].expand(xs.shape[0])
            t = times[k + 1].expand(xs.shape[0])
            dt = times[k + 1] - times[k]
            vs, vd = velocity_fn(xs, xd, r, t)
            xs = xs + dt * vs
            xd = xd + dt * vd
        return xs, xd
