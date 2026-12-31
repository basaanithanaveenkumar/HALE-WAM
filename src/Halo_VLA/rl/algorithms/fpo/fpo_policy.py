"""Sampler-agnostic flow policy wrapper for FPO rollouts."""

from __future__ import annotations

import torch
from torch import nn


class FPOPolicy(nn.Module):
    """Wraps a flow actor exposing ``.velocity(x_t, t, obs)`` for ODE rollout sampling.

    FPO does not require exact action log-probabilities during rollouts, so
    :meth:`sample_with_extras` returns zero log-probabilities alongside the
    sampled base noise ``x_0`` used to integrate ``t: 0 -> 1``.
    """

    def __init__(
        self,
        actor: nn.Module,
        num_flow_steps: int | None = None,
        init_noise_std: float = 1.0,
    ) -> None:
        super().__init__()
        if init_noise_std <= 0.0:
            raise ValueError(f"init_noise_std must be > 0, got {init_noise_std}")
        steps = num_flow_steps if num_flow_steps is not None else int(getattr(actor, "num_steps", 8))
        if steps < 1:
            raise ValueError(f"num_flow_steps must be >= 1, got {steps}")
        self.actor = actor
        self.obs_dim = int(actor.obs_dim)
        self.act_dim = int(actor.act_dim)
        self.num_steps = int(steps)
        self.init_noise_std = float(init_noise_std)

    def _sample_base_noise(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        explore: bool,
        generators: list[torch.Generator] | None,
    ) -> torch.Tensor:
        """Sample initial flow noise ``x_0 [B, A]`` or zeros for deterministic eval."""
        if not explore:
            return torch.zeros((batch_size, self.act_dim), device=device, dtype=dtype)  # [B, A]
        if generators is not None:
            if len(generators) != batch_size:
                raise ValueError(
                    f"Expected {batch_size} generators for batch, got {len(generators)}"
                )
            rows = [
                torch.randn((1, self.act_dim), device=gen.device, dtype=torch.float32, generator=gen)  # [1, A]
                for gen in generators
            ]
            noise = torch.cat(rows, dim=0).to(device=device, dtype=dtype)  # [B, A]
        else:
            noise = torch.randn((batch_size, self.act_dim), device=device, dtype=dtype)  # [B, A]
        return noise * self.init_noise_std  # [B, A]

    def integrate_ode(self, obs: torch.Tensor, x_0: torch.Tensor) -> torch.Tensor:
        """Integrate the deterministic Euler ODE from ``t = 0`` to ``t = 1``."""
        bsz = obs.size(0)
        dt = 1.0 / self.num_steps
        x = x_0  # [B, A]
        for step_idx in range(self.num_steps):
            t = torch.full((bsz,), step_idx * dt, device=obs.device, dtype=x.dtype)  # [B]
            vel = self.actor.velocity(x, t, obs)  # [B, A]
            x = x + vel * dt  # [B, A]
        return x  # [B, A]

    def sample_with_extras(
        self,
        obs: torch.Tensor,
        explore: bool = True,
        generators: list[torch.Generator] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Sample action ``x_1 [B, A]``, placeholder log-prob ``zeros([B])``, and base noise."""
        if obs.ndim != 2:
            raise ValueError(f"obs must be 2-D [B, O], got shape {tuple(obs.shape)}")
        bsz = obs.size(0)
        x_0 = self._sample_base_noise(bsz, obs.device, obs.dtype, explore, generators)  # [B, A]
        x_1 = self.integrate_ode(obs, x_0)  # [B, A]
        log_prob = torch.zeros(bsz, device=x_1.device, dtype=x_1.dtype)  # [B]
        return x_1, log_prob, {"base_noise": x_0}

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Delegate velocity evaluation ``v_theta(x_t, t, obs)`` to the wrapped actor."""
        return self.actor.velocity(x_t, t, obs)  # [B, A]

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action mean via Euler ODE starting from ``x_0 = 0``."""
        x_1, _, _ = self.sample_with_extras(obs, explore=False)
        return x_1  # [B, A]
