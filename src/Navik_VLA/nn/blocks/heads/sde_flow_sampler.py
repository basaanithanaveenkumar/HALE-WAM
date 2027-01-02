"""Stochastic SDE sampler for Flow Matching with tractable per-step Gaussian log-probabilities."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from Navik_VLA.core.exceptions import NavikVLAConfigError

SDE_SCHEDULES = ("constant", "cosine", "linear_decay")


class SDEFlowSampler:
    """Converts a deterministic flow-matching ODE ``dx = v(x, t, cond) dt`` into a stochastic SDE:

        ``x_{k+1} = x_k + v(x_k, t_k, cond) * dt + sigma(t_k) * sqrt(dt) * eps``

    At every integration step ``k``, the transition ``x_{k+1} | x_k`` is an isotropic Gaussian
    ``N(mu_k, s_k^2 I)`` where ``mu_k = x_k + v_k * dt`` and ``s_k = sigma(t_k) * sqrt(dt)``.
    Summing the closed-form step log-densities produces exact trajectory log-probabilities
    ``log p_theta(x_{1..K} | x_0, cond)`` for multi-trajectory RL (PPO / GRPO) and exploration.

    Args:
        num_steps: Euler-Maruyama integration steps from ``t=0`` to ``t=1``.
        sigma: base diffusion noise scale.
        schedule: noise schedule across flow time: ``"constant"``, ``"cosine"``, or ``"linear_decay"``.
        min_std: lower floor on per-step std ``s_k`` for numerical log-prob stability.
    """

    def __init__(
        self,
        num_steps: int = 24,
        sigma: float = 0.15,
        schedule: str = "cosine",
        min_std: float = 1e-4,
    ) -> None:
        if schedule not in SDE_SCHEDULES:
            raise NavikVLAConfigError(f"flow_sde_schedule must be one of {SDE_SCHEDULES}, got {schedule!r}")
        if num_steps < 1:
            raise NavikVLAConfigError(f"num_steps must be >= 1, got {num_steps}")
        if sigma < 0:
            raise NavikVLAConfigError(f"sigma must be >= 0, got {sigma}")
        self.num_steps = int(num_steps)
        self.sigma = float(sigma)
        self.schedule = schedule
        self.min_std = float(min_std)

    def sigma_at(self, t_scalar: float) -> float:
        """Diffusion noise coefficient ``sigma(t)`` at integration time ``t in [0, 1)``."""
        t = min(max(float(t_scalar), 0.0), 1.0)
        if self.schedule == "constant":
            return self.sigma
        if self.schedule == "linear_decay":
            return self.sigma * max(0.0, 1.0 - t)
        return self.sigma * math.cos(0.5 * math.pi * t)

    def step_std(self, step_index: int) -> float:
        """Per-step Gaussian transition std ``s_k = max(sigma(t_k) * sqrt(dt), min_std)``."""
        dt = 1.0 / self.num_steps
        t_val = step_index * dt
        return max(self.sigma_at(t_val) * math.sqrt(dt), self.min_std)

    @staticmethod
    def _gaussian_log_prob(x_next: torch.Tensor, mean: torch.Tensor, std: float) -> torch.Tensor:
        """Isotropic Gaussian log density ``log N(x_next | mean, std^2 I)`` summed over dims -> ``[B]``."""
        diff = (x_next.float() - mean.float()) / std
        log_2pi_s2 = math.log(2.0 * math.pi) + 2.0 * math.log(std)
        return -0.5 * (diff.pow(2) + log_2pi_s2).sum(dim=-1)

    @staticmethod
    def _gaussian_entropy(dim: int, std: float) -> float:
        """Closed-form differential entropy ``(D / 2) * log(2 * pi * e * std^2)``."""
        return 0.5 * dim * (math.log(2.0 * math.pi * math.e) + 2.0 * math.log(std))

    @torch.no_grad()
    def sample(
        self,
        velocity_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        cond: torch.Tensor,
        flat_dim: int,
        n_trajectories: int = 1,
    ) -> dict[str, torch.Tensor]:
        """Roll out ``n_trajectories`` stochastic SDE trajectories in parallel for each ``cond [B, O]``.

        Returns:
            dict with:
            - ``samples``: ``[B, N, flat_dim]`` terminal action trajectories
            - ``log_probs``: ``[B, N]`` joint trajectory transition log-probabilities
            - ``probs``: ``[B, N]`` normalized softmax probabilities across the ``N`` trajectories
            - ``entropy``: ``[B, N]`` total Gaussian transition entropy across integration steps
            - ``chain``: ``[B, N, num_steps + 1, flat_dim]`` full intermediate states for PPO replay
        """
        if n_trajectories < 1:
            raise NavikVLAConfigError(f"n_trajectories must be >= 1, got {n_trajectories}")
        batch_size, obs_dim = cond.shape
        n_traj = int(n_trajectories)
        device = cond.device
        dtype = cond.dtype

        cond_rep = cond.unsqueeze(1).expand(batch_size, n_traj, obs_dim).reshape(batch_size * n_traj, obs_dim)
        x = torch.randn(batch_size * n_traj, flat_dim, device=device, dtype=torch.float32)
        chain = [x.view(batch_size, n_traj, flat_dim)]
        total_log_prob = torch.zeros(batch_size * n_traj, device=device, dtype=torch.float32)
        total_entropy = 0.0
        dt = 1.0 / self.num_steps

        for k in range(self.num_steps):
            t = torch.full((batch_size * n_traj,), k * dt, device=device, dtype=torch.float32)
            v = velocity_fn(x.to(dtype), t.to(dtype), cond_rep).float()
            mu = x + v * dt
            std = self.step_std(k)
            eps = torch.randn_like(mu)
            x_next = mu + std * eps
            total_log_prob = total_log_prob + self._gaussian_log_prob(x_next, mu, std)
            total_entropy += self._gaussian_entropy(flat_dim, std)
            x = x_next
            chain.append(x.view(batch_size, n_traj, flat_dim))

        log_probs = total_log_prob.view(batch_size, n_traj)
        probs = torch.softmax(log_probs, dim=-1)
        entropy = torch.full_like(log_probs, total_entropy)
        return {
            "samples": x.view(batch_size, n_traj, flat_dim),
            "log_probs": log_probs,
            "probs": probs,
            "entropy": entropy,
            "chain": torch.stack(chain, dim=2),
        }

    def evaluate_log_prob(
        self,
        velocity_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        cond: torch.Tensor,
        chain: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable re-evaluation of trajectory log-probs and entropy for saved ``chain [B, N, K+1, A]``.

        Used during PPO / GRPO minibatch gradient updates so ``ratio = exp(new_lp - old_lp)`` is exact.
        """
        batch_size, n_traj, steps_plus_one, flat_dim = chain.shape
        obs_dim = cond.size(-1)
        dtype = cond.dtype
        num_steps = steps_plus_one - 1
        if num_steps != self.num_steps:
            raise NavikVLAConfigError(f"chain has {num_steps} steps but sampler expects {self.num_steps}")

        cond_rep = cond.unsqueeze(1).expand(batch_size, n_traj, obs_dim).reshape(batch_size * n_traj, obs_dim)
        total_lp = torch.zeros(batch_size * n_traj, device=chain.device, dtype=torch.float32)
        total_entropy = 0.0
        dt = 1.0 / num_steps

        for k in range(num_steps):
            x_k = chain[:, :, k].reshape(batch_size * n_traj, flat_dim)
            x_next = chain[:, :, k + 1].reshape(batch_size * n_traj, flat_dim)
            t = torch.full((batch_size * n_traj,), k * dt, device=chain.device, dtype=torch.float32)
            v = velocity_fn(x_k.to(dtype), t.to(dtype), cond_rep).float()
            mu = x_k + v * dt
            std = self.step_std(k)
            total_lp = total_lp + self._gaussian_log_prob(x_next, mu, std)
            total_entropy += self._gaussian_entropy(flat_dim, std)

        log_probs = total_lp.view(batch_size, n_traj)
        entropy = torch.full_like(log_probs, total_entropy)
        return log_probs, entropy
