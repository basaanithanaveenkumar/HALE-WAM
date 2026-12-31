"""Conditional Flow Matching (CFM) ELBO ratio proxy for FPO."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class CFMRatioEstimator:
    """Estimates the FPO importance-ratio proxy using shared ``(t, eps)`` CFM draws.

    Given HALE-WAM's ``t: 0 -> 1`` flow convention:
      ``x_t = (1 - t) * eps + t * x_1``
      ``u   = x_1 - eps``
      ``log_ratio = clamp((L_old.detach() - L_new) * ratio_temperature, -max_log_ratio, max_log_ratio)``
      ``rho_fpo   = exp(log_ratio)``
    """

    def __init__(
        self,
        num_cfm_samples: int = 8,
        ratio_temperature: float = 1.0,
        max_log_ratio: float = 10.0,
        loss_type: str = "mse",
        huber_delta: float = 1.0,
        t_min: float = 0.02,
        t_max: float = 0.98,
        use_recorded_noise: bool = True,
    ) -> None:
        if num_cfm_samples < 1:
            raise ValueError(f"num_cfm_samples must be >= 1, got {num_cfm_samples}")
        if ratio_temperature <= 0.0:
            raise ValueError(f"ratio_temperature must be > 0, got {ratio_temperature}")
        if max_log_ratio <= 0.0:
            raise ValueError(f"max_log_ratio must be > 0, got {max_log_ratio}")
        if loss_type not in ("mse", "huber"):
            raise ValueError(f"loss_type must be 'mse' or 'huber', got {loss_type!r}")
        if huber_delta <= 0.0:
            raise ValueError(f"huber_delta must be > 0, got {huber_delta}")
        if not (0.0 <= t_min < t_max <= 1.0):
            raise ValueError(
                f"Expected 0.0 <= t_min < t_max <= 1.0, got t_min={t_min}, t_max={t_max}"
            )
        self.num_cfm_samples = int(num_cfm_samples)
        self.ratio_temperature = float(ratio_temperature)
        self.max_log_ratio = float(max_log_ratio)
        self.loss_type = loss_type
        self.huber_delta = float(huber_delta)
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.use_recorded_noise = bool(use_recorded_noise)

    def _per_sample_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute per-sample CFM loss averaged over action dimensions."""
        if self.loss_type == "huber":
            err = F.huber_loss(pred, target, reduction="none", delta=self.huber_delta)  # [M*B, A]
        else:
            diff = pred - target  # [M*B, A]
            err = diff * diff  # [M*B, A]
        return err.mean(dim=-1)  # [M*B]

    def _sample_pairs(
        self,
        actions: torch.Tensor,
        base_noise: torch.Tensor | None,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw shared flow times ``t [M, B]`` and noise ``eps [M, B, A]``."""
        bsz, act_dim = actions.shape
        num_m = self.num_cfm_samples
        rng_device = generator.device if generator is not None else actions.device
        t_unit = torch.rand(
            (num_m, bsz),
            device=rng_device,
            dtype=torch.float32,
            generator=generator,
        ).to(device=actions.device, dtype=actions.dtype)  # [M, B]
        t_samples = self.t_min + t_unit * (self.t_max - self.t_min)  # [M, B]
        eps_samples = torch.randn(
            (num_m, bsz, act_dim),
            device=rng_device,
            dtype=torch.float32,
            generator=generator,
        ).to(device=actions.device, dtype=actions.dtype)  # [M, B, A]
        if self.use_recorded_noise and base_noise is not None:
            if base_noise.shape != actions.shape:
                raise ValueError(
                    f"base_noise shape {tuple(base_noise.shape)} must match actions {tuple(actions.shape)}"
                )
            eps_samples = eps_samples.clone()  # avoid in-place mutation of autograd tensors
            eps_samples[0] = base_noise.to(device=actions.device, dtype=actions.dtype)  # [B, A]
        return t_samples, eps_samples

    def estimate(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        actor: nn.Module,
        old_actor: nn.Module,
        base_noise: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute CFM ELBO ratio proxy and losses for a batch of ``(obs, actions)``."""
        if obs.ndim != 2:
            raise ValueError(f"obs must be 2-D [B, O], got shape {tuple(obs.shape)}")
        if actions.ndim != 2:
            raise ValueError(f"actions must be 2-D [B, A], got shape {tuple(actions.shape)}")
        if obs.size(0) != actions.size(0):
            raise ValueError(
                f"Batch mismatch between obs ({obs.size(0)}) and actions ({actions.size(0)})"
            )
        bsz = actions.size(0)
        num_m = self.num_cfm_samples
        t_samples, eps_samples = self._sample_pairs(actions, base_noise, generator)
        x1_exp = actions.unsqueeze(0).expand(num_m, -1, -1)  # [M, B, A]
        t_exp = t_samples.unsqueeze(-1)  # [M, B, 1]
        x_t = (1.0 - t_exp) * eps_samples + t_exp * x1_exp  # [M, B, A]
        target_u = x1_exp - eps_samples  # [M, B, A]
        x_t_flat = x_t.reshape(num_m * bsz, actions.size(1))  # [M*B, A]
        target_flat = target_u.reshape(num_m * bsz, actions.size(1))  # [M*B, A]
        t_flat = t_samples.reshape(num_m * bsz)  # [M*B]
        obs_flat = obs.unsqueeze(0).expand(num_m, -1, -1).reshape(num_m * bsz, obs.size(1))  # [M*B, O]

        with torch.no_grad():
            vel_old = old_actor.velocity(x_t_flat, t_flat, obs_flat)  # [M*B, A]
            loss_old_flat = self._per_sample_loss(vel_old, target_flat)  # [M*B]
            cfm_loss_old = loss_old_flat.view(num_m, bsz).mean(dim=0)  # [B]

        vel_new = actor.velocity(x_t_flat, t_flat, obs_flat)  # [M*B, A]
        loss_new_flat = self._per_sample_loss(vel_new, target_flat)  # [M*B]
        cfm_loss_new = loss_new_flat.view(num_m, bsz).mean(dim=0)  # [B]

        raw_log_ratio = (cfm_loss_old.detach() - cfm_loss_new) * self.ratio_temperature  # [B]
        log_ratio = torch.clamp(raw_log_ratio, -self.max_log_ratio, self.max_log_ratio)  # [B]
        ratio = torch.exp(log_ratio)  # [B]
        return {
            "ratio": ratio,
            "log_ratio": log_ratio,
            "cfm_loss_new": cfm_loss_new,
            "cfm_loss_old": cfm_loss_old,
        }
