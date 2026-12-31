"""Fokker-Planck marginal-preserving ODE-to-SDE sampler for flow matching (t: 0 -> 1)."""

from __future__ import annotations

import math

import torch
from torch import nn

from Halo_VLA.rl.algorithms.flow_grpo.flow_grpo_config import FlowGRPOConfig


class MarginalSDESampler:
    """Converts a probability-flow ODE ``dx = v(x, t) dt`` into a marginal-preserving SDE.

    Uses HALE-WAM's ``t: 0 (noise) -> 1 (data)`` linear interpolation convention:
    ``x_t = (1 - t) * eps + t * x_1``. Under this convention, the marginal score is
    ``score(x_t, t) = (t * v_t - x_t) / max(1 - t, min_remaining)``, yielding the
    Fokker-Planck drift ``v_t + 0.5 * sigma_t^2 * score(x_t, t)``.
    """

    def __init__(self, config: FlowGRPOConfig) -> None:
        self.config = config

    def sigma_at(self, t_value: float) -> float:
        """Compute clamped diffusion coefficient ``sigma_t`` at flow time ``t``."""
        cfg = self.config
        if t_value < 0.0 or t_value > 1.0:
            raise ValueError(f"flow time t must be in [0, 1], got {t_value}")
        if cfg.schedule == "flow_grpo":
            rem = max(1.0 - t_value, cfg.min_remaining)
            cur = max(t_value, cfg.min_t)
            raw = cfg.noise_level * math.sqrt(rem / cur)
        elif cfg.schedule == "cosine":
            raw = cfg.noise_level * math.cos(0.5 * math.pi * t_value)
        elif cfg.schedule == "constant":
            raw = cfg.noise_level
        else:
            raise ValueError(f"Unsupported Flow-GRPO noise schedule: {cfg.schedule!r}")
        return float(min(max(raw, cfg.min_std), cfg.max_sigma))

    def _active_step_indices(self, num_steps: int) -> set[int]:
        """Return step indices included in log-prob and KL accumulation."""
        if num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}")
        frac = self.config.train_timestep_fraction
        count = max(1, int(round(num_steps * frac)))
        start = num_steps - count
        return set(range(start, num_steps))

    def _drift_and_std(
        self,
        actor: nn.Module,
        x_t: torch.Tensor,
        t_value: float,
        obs: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Compute Euler-Maruyama mean ``mu_k``, step ``std_k``, and raw ``sigma_k``."""
        bsz = x_t.size(0)
        t_vec = torch.full((bsz,), t_value, device=x_t.device, dtype=x_t.dtype)  # [B]
        vel = actor.velocity(x_t, t_vec, obs).float()  # [B, A]
        sigma = self.sigma_at(t_value)
        rem = max(1.0 - t_value, self.config.min_remaining)
        score = (t_value * vel - x_t.float()) / rem  # [B, A]
        drift = vel + 0.5 * (sigma * sigma) * score  # [B, A]
        mu = x_t.float() + drift * dt  # [B, A]
        std = max(sigma * math.sqrt(dt), self.config.min_std)
        return mu, torch.full((bsz, 1), std, device=x_t.device, dtype=torch.float32), sigma

    @staticmethod
    def step_log_prob(
        x_next: torch.Tensor,
        mu: torch.Tensor,
        std: torch.Tensor,
    ) -> torch.Tensor:
        """Exact isotropic Gaussian transition log-probability summed over action dims."""
        diff = (x_next.float() - mu.float()) / std.float()  # [B, A]
        log_norm = torch.log(std.float()) + 0.5 * math.log(2.0 * math.pi)  # [B, 1]
        per_dim = -0.5 * diff.pow(2) - log_norm  # [B, A]
        return per_dim.sum(dim=-1)  # [B]

    @staticmethod
    def _draw_noise(
        shape: tuple[int, int],
        device: torch.device,
        generators: list[torch.Generator] | None,
    ) -> torch.Tensor:
        """Sample standard normal noise, honoring per-sample CPU generators if provided."""
        if generators is None:
            return torch.randn(shape, device=device, dtype=torch.float32)  # [B, A]
        bsz, act_dim = shape
        if len(generators) != bsz:
            raise ValueError(
                f"Expected {bsz} generators to match batch size, got {len(generators)}"
            )
        rows = [
            torch.randn(act_dim, generator=g, device=g.device, dtype=torch.float32).to(device)
            for g in generators
        ]
        return torch.stack(rows, dim=0)  # [B, A]

    def sample(
        self,
        actor: nn.Module,
        obs: torch.Tensor,
        num_steps: int | None = None,
        generators: list[torch.Generator] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Euler-Maruyama SDE sampling and return ``(x_K, total_log_prob, chain)``."""
        steps = self.config.train_steps if num_steps is None else int(num_steps)
        active = self._active_step_indices(steps)
        bsz = obs.size(0)
        act_dim = int(actor.act_dim)
        x = torch.zeros(bsz, act_dim, device=obs.device, dtype=torch.float32)  # [B, A]
        chain_steps: list[torch.Tensor] = [x]
        total_lp = torch.zeros(bsz, device=obs.device, dtype=torch.float32)  # [B]
        dt = 1.0 / float(steps)

        for idx in range(steps):
            t_value = idx * dt
            mu, std, _ = self._drift_and_std(actor, x, t_value, obs, dt)  # [B, A], [B, 1]
            eps = self._draw_noise((bsz, act_dim), obs.device, generators)  # [B, A]
            x_next = mu + std * eps  # [B, A]
            if idx in active:
                total_lp = total_lp + self.step_log_prob(x_next, mu, std)  # [B]
            x = x_next
            chain_steps.append(x)

        chain = torch.stack(chain_steps, dim=1)  # [B, K+1, A]
        return x, total_lp, chain

    def evaluate_chain(
        self,
        actor: nn.Module,
        obs: torch.Tensor,
        chain: torch.Tensor,
        ref_actor: nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        """Re-evaluate a saved SDE chain for exact log-prob and analytical ref-KL."""
        if chain.ndim != 3:
            raise ValueError(f"chain must have shape [B, K+1, A], got {tuple(chain.shape)}")
        bsz, chain_len, _ = chain.shape
        if chain_len < 2:
            raise ValueError(f"chain must contain at least 2 states (K >= 1), got {chain_len}")
        if obs.size(0) != bsz:
            raise ValueError(f"obs batch ({obs.size(0)}) != chain batch ({bsz})")

        steps = chain_len - 1
        active = self._active_step_indices(steps)
        dt = 1.0 / float(steps)
        total_lp = torch.zeros(bsz, device=obs.device, dtype=torch.float32)  # [B]
        total_kl = (
            torch.zeros(bsz, device=obs.device, dtype=torch.float32)
            if ref_actor is not None
            else None
        )  # [B] | None
        stds: list[float] = []

        for idx in range(steps):
            if idx not in active:
                continue
            t_value = idx * dt
            x_curr = chain[:, idx, :].to(obs.device, dtype=torch.float32)  # [B, A]
            x_next = chain[:, idx + 1, :].to(obs.device, dtype=torch.float32)  # [B, A]
            mu, std, _ = self._drift_and_std(actor, x_curr, t_value, obs, dt)  # [B, A], [B, 1]
            total_lp = total_lp + self.step_log_prob(x_next, mu, std)  # [B]
            stds.append(float(std[0, 0].item()))
            if ref_actor is not None and total_kl is not None:
                with torch.no_grad():
                    mu_ref, _, _ = self._drift_and_std(ref_actor, x_curr, t_value, obs, dt)  # [B, A]
                diff_sq = (mu - mu_ref).pow(2)  # [B, A]
                step_kl = 0.5 * (diff_sq / std.pow(2)).sum(dim=-1)  # [B]
                total_kl = total_kl + step_kl  # [B]

        mean_std = float(sum(stds) / max(1, len(stds)))
        return total_lp, total_kl, mean_std

    def sample_ode(
        self,
        actor: nn.Module,
        obs: torch.Tensor,
        num_steps: int | None = None,
    ) -> torch.Tensor:
        """Integrate the deterministic probability-flow ODE from ``x_0 = 0``."""
        steps = self.config.eval_steps if num_steps is None else int(num_steps)
        if steps <= 0:
            raise ValueError(f"eval num_steps must be positive, got {steps}")
        bsz = obs.size(0)
        act_dim = int(actor.act_dim)
        x = torch.zeros(bsz, act_dim, device=obs.device, dtype=torch.float32)  # [B, A]
        dt = 1.0 / float(steps)

        for idx in range(steps):
            t_value = idx * dt
            t_vec = torch.full((bsz,), t_value, device=obs.device, dtype=torch.float32)  # [B]
            vel = actor.velocity(x, t_vec, obs).float()  # [B, A]
            x = x + dt * vel  # [B, A]
        return x
