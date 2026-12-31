"""π_RL two-layer VLA denoising MDP policy (Flow-Noise and Flow-SDE modes)."""

from __future__ import annotations

import math

import torch
from torch import nn

from Halo_VLA.rl.algorithms.flow_grpo.flow_grpo_config import FlowGRPOConfig
from Halo_VLA.rl.algorithms.flow_grpo.marginal_sde_sampler import MarginalSDESampler
from Halo_VLA.rl.algorithms.pi_rl.pi_rl_config import PiRLConfig
from Halo_VLA.rl.algorithms.reinflow.noise_network import NoiseNetwork

_LOG_TWO_PI = math.log(2.0 * math.pi)


class PiRLPolicy(nn.Module):
    """Wraps a flow-matching actor in π_RL's two-layer ODE-to-MDP formulation.

    Supports ``mode="flow_noise"`` (learned discrete-time :class:`NoiseNetwork`)
    and ``mode="flow_sde"`` (Fokker-Planck :class:`MarginalSDESampler`).
    """

    def __init__(
        self,
        base_actor: nn.Module,
        config: PiRLConfig | None = None,
        noise_net: NoiseNetwork | None = None,
        *,
        mode: str | None = None,
        num_steps: int | None = None,
    ) -> None:
        super().__init__()
        for attr in ("velocity", "obs_dim", "act_dim", "num_steps"):
            if not hasattr(base_actor, attr):
                raise ValueError(f"base_actor must expose attribute/method '{attr}'")
        cfg = config if config is not None else PiRLConfig()
        resolved_mode = cfg.mode if mode is None else mode
        if resolved_mode not in ("flow_noise", "flow_sde"):
            raise ValueError(f"Unsupported mode {resolved_mode!r}; expected 'flow_noise' or 'flow_sde'")
        resolved_steps = int(cfg.num_flow_steps if num_steps is None else num_steps)
        if resolved_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {resolved_steps}")

        self.base_actor = base_actor
        self.config = cfg
        self.mode = resolved_mode
        self.obs_dim = int(base_actor.obs_dim)
        self.act_dim = int(base_actor.act_dim)
        self.num_steps = resolved_steps
        self.eval_steps = int(cfg.eval_steps)
        self.stochastic_init = bool(cfg.stochastic_init)
        self.noise_net: NoiseNetwork | None = None
        self.sde_sampler: MarginalSDESampler | None = None

        if self.mode == "flow_noise":
            self.noise_net = noise_net if noise_net is not None else NoiseNetwork(
                obs_dim=self.obs_dim,
                act_dim=self.act_dim,
                hidden_dim=cfg.noise_hidden_dim,
                sigma_min=cfg.sigma_min,
                sigma_max=cfg.sigma_max,
                init_sigma=cfg.init_sigma,
            )
        else:
            sde_cfg = FlowGRPOConfig(
                train_steps=self.num_steps,
                eval_steps=self.eval_steps,
                noise_level=cfg.noise_level,
                schedule=cfg.schedule,
                min_std=cfg.sigma_min,
                max_sigma=cfg.sigma_max,
                min_remaining=cfg.min_remaining,
                min_t=cfg.min_t,
            )
            self.sde_sampler = MarginalSDESampler(sde_cfg)

    @staticmethod
    def _sample_normal(
        shape: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
        generators: list[torch.Generator] | None,
    ) -> torch.Tensor:
        """Sample standard normal ``[B, A]``, safely honoring CPU/CUDA per-item generators."""
        if generators is None:
            return torch.randn(shape, device=device, dtype=dtype)  # [B, A]
        if len(generators) != shape[0]:
            raise ValueError(f"Expected {shape[0]} generators, got {len(generators)}")
        rows = [
            torch.randn((shape[1],), generator=g, device=g.device, dtype=torch.float32)
            for g in generators
        ]
        return torch.stack(rows, dim=0).to(device=device, dtype=dtype)  # [B, A]

    @staticmethod
    def _gaussian_stats(
        sample: torch.Tensor,
        mean: torch.Tensor,
        sigma: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return diagonal Gaussian ``(log_prob [B], entropy [B])`` summed over action dim."""
        scaled = (sample - mean) / sigma  # [B, A]
        log_sigma = torch.log(sigma)  # [B, A] or [B, 1]
        lp = (-0.5 * (scaled.pow(2) + _LOG_TWO_PI) - log_sigma).sum(dim=-1)  # [B]
        ent = (0.5 * (1.0 + _LOG_TWO_PI) + log_sigma).expand_as(scaled).sum(dim=-1)  # [B]
        return lp, ent

    def _step_params(
        self,
        actor: nn.Module,
        x_k: torch.Tensor,
        t_val: float,
        obs: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute transition ``(mean [B, A], sigma [B, A]|[B, 1])`` for either mode."""
        bsz = x_k.size(0)
        if self.mode == "flow_noise":
            assert self.noise_net is not None
            t_vec = torch.full((bsz,), t_val, device=x_k.device, dtype=torch.float32)  # [B]
            vel = actor.velocity(x_k, t_vec, obs).float()  # [B, A]
            mu = x_k + vel * dt  # [B, A]
            sigma = self.noise_net(t_vec, x_k, obs).float()  # [B, A]
            return mu, sigma
        assert self.sde_sampler is not None
        mu, std, _ = self.sde_sampler._drift_and_std(actor, x_k, t_val, obs, dt)  # [B, A], [B, 1]
        return mu, std

    def sample_with_extras(
        self,
        obs: torch.Tensor,
        explore: bool = True,
        generators: list[torch.Generator] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Sample action ``(x_K [B, A], log_prob [B], {"chain": [B, K+1, A]})``."""
        if obs.ndim != 2:
            raise ValueError(f"Expected obs with shape [B, O], got {tuple(obs.shape)}")
        bsz, device, dtype = obs.size(0), obs.device, torch.float32
        steps = self.num_steps if explore else self.eval_steps
        dt = 1.0 / float(steps)
        if explore and self.stochastic_init:
            x = self._sample_normal((bsz, self.act_dim), device, dtype, generators)  # [B, A]
        else:
            x = torch.zeros((bsz, self.act_dim), device=device, dtype=dtype)  # [B, A]
        chain_steps = [x]
        total_lp = torch.zeros((bsz,), device=device, dtype=dtype)  # [B]

        for idx in range(steps):
            t_val = idx * dt
            if explore:
                mu, sigma = self._step_params(self.base_actor, x, t_val, obs, dt)
                eps = self._sample_normal((bsz, self.act_dim), device, dtype, generators)  # [B, A]
                x_next = mu + sigma * eps  # [B, A]
                step_lp, _ = self._gaussian_stats(x_next, mu, sigma)  # [B]
                total_lp = total_lp + step_lp  # [B]
            else:
                t_vec = torch.full((bsz,), t_val, device=device, dtype=dtype)  # [B]
                x_next = x + self.base_actor.velocity(x, t_vec, obs).float() * dt  # [B, A]
            chain_steps.append(x_next)
            x = x_next
        return x, total_lp, {"chain": torch.stack(chain_steps, dim=1)}  # [B, K+1, A]

    def evaluate_chain(
        self,
        obs: torch.Tensor,
        chain: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Recompute ``(log_prob [N], entropy [N], mean_sigma [scalar])`` for a saved chain."""
        if obs.ndim != 2:
            raise ValueError(f"Expected obs with shape [N, O], got {tuple(obs.shape)}")
        expected = (obs.size(0), self.num_steps + 1, self.act_dim)
        if chain.ndim != 3 or tuple(chain.shape) != expected:
            raise ValueError(f"Expected chain shape {expected}, got {tuple(chain.shape)}")
        bsz, device, dtype = obs.size(0), obs.device, torch.float32
        dt = 1.0 / float(self.num_steps)
        total_lp = torch.zeros((bsz,), device=device, dtype=dtype)  # [N]
        total_ent = torch.zeros((bsz,), device=device, dtype=dtype)  # [N]
        sigma_sum = torch.zeros((), device=device, dtype=dtype)  # scalar

        for idx in range(self.num_steps):
            x_k = chain[:, idx, :].to(device=device, dtype=dtype)  # [N, A]
            x_next = chain[:, idx + 1, :].to(device=device, dtype=dtype)  # [N, A]
            mu, sigma = self._step_params(self.base_actor, x_k, idx * dt, obs, dt)
            step_lp, step_ent = self._gaussian_stats(x_next, mu, sigma)  # [N], [N]
            total_lp = total_lp + step_lp  # [N]
            total_ent = total_ent + step_ent  # [N]
            sigma_sum = sigma_sum + sigma.mean()  # scalar
        return total_lp, total_ent, sigma_sum / float(self.num_steps)

    def ref_kl(self, obs: torch.Tensor, chain: torch.Tensor, ref_actor: nn.Module) -> torch.Tensor:
        """Analytical Gaussian KL ``D_KL(pi(.|obs) || pi_ref(.|obs))`` along a saved chain ``[N]``."""
        bsz, device, dtype = obs.size(0), obs.device, torch.float32
        dt = 1.0 / float(self.num_steps)
        total_kl = torch.zeros((bsz,), device=device, dtype=dtype)  # [N]
        for idx in range(self.num_steps):
            x_k = chain[:, idx, :].to(device=device, dtype=dtype)  # [N, A]
            t_val = idx * dt
            mu, sigma = self._step_params(self.base_actor, x_k, t_val, obs, dt)
            with torch.no_grad():
                mu_ref, _ = self._step_params(ref_actor, x_k, t_val, obs, dt)
            total_kl = total_kl + 0.5 * ((mu - mu_ref) / sigma).pow(2).sum(dim=-1)  # [N]
        return total_kl

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return deterministic ODE action ``x_K [B, A]``."""
        action, _, _ = self.sample_with_extras(obs, explore=False)
        return action
