"""ReinFlow stochastic Markov-chain policy wrapping a flow-matching actor."""

from __future__ import annotations

import math

import torch
from torch import nn

from Halo_VLA.rl.algorithms.reinflow.noise_network import NoiseNetwork
from Halo_VLA.rl.algorithms.reinflow.reinflow_config import ReinFlowConfig

_LOG_TWO_PI = math.log(2.0 * math.pi)


class ReinFlowPolicy(nn.Module):
    """Turns a deterministic flow-matching velocity field into a discrete-time Gaussian MDP.

    Using HALE-WAM's ``t: 0 -> 1`` Euler convention with ``K = num_steps`` and ``dt = 1 / K``:
    at each step ``k``, ``mu_k = x_k + v_theta(x_k, t_k, obs) * dt``. During exploration,
    ``x_{k+1} = mu_k + sigma_phi(t_k, x_k, obs) * eps_k``; during evaluation, ``sigma`` is
    discarded and the deterministic ODE ``x_{k+1} = mu_k`` is rolled out.
    """

    def __init__(
        self,
        base_actor: nn.Module,
        noise_net: NoiseNetwork | None = None,
        *,
        config: ReinFlowConfig | None = None,
        num_steps: int | None = None,
        stochastic_init: bool | None = None,
    ) -> None:
        super().__init__()
        self._validate_base_actor(base_actor)
        self.base_actor = base_actor
        self.obs_dim = int(base_actor.obs_dim)
        self.act_dim = int(base_actor.act_dim)

        cfg = config
        if num_steps is not None:
            resolved_steps = int(num_steps)
        elif cfg is not None:
            resolved_steps = int(cfg.num_flow_steps)
        else:
            resolved_steps = int(base_actor.num_steps)
        if resolved_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {resolved_steps}")
        self.num_steps = resolved_steps

        if stochastic_init is not None:
            self.stochastic_init = bool(stochastic_init)
        elif cfg is not None:
            self.stochastic_init = bool(cfg.stochastic_init)
        else:
            self.stochastic_init = False

        if noise_net is None:
            hidden_dim = cfg.noise_hidden_dim if cfg is not None else 128
            sigma_min = cfg.sigma_min if cfg is not None else 0.01
            sigma_max = cfg.sigma_max if cfg is not None else 0.5
            init_sigma = cfg.init_sigma if cfg is not None else 0.1
            noise_net = NoiseNetwork(
                obs_dim=self.obs_dim,
                act_dim=self.act_dim,
                hidden_dim=hidden_dim,
                sigma_min=sigma_min,
                sigma_max=sigma_max,
                init_sigma=init_sigma,
            )
        self.noise_net = noise_net

    @staticmethod
    def _validate_base_actor(base_actor: nn.Module) -> None:
        """Verify that ``base_actor`` exposes the required flow-matching interface."""
        for attr in ("velocity", "act_dim", "obs_dim", "num_steps"):
            if not hasattr(base_actor, attr):
                raise ValueError(f"base_actor must expose attribute/method '{attr}'")

    def _sample_normal(
        self,
        shape: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
        generators: list[torch.Generator] | None,
    ) -> torch.Tensor:
        """Sample standard normal noise ``[B, A]``, optionally with per-item generators."""
        if generators is None:
            return torch.randn(shape, device=device, dtype=dtype)  # [B, A]
        if len(generators) != shape[0]:
            raise ValueError(
                f"Expected {shape[0]} generators to match batch size, got {len(generators)}"
            )
        rows = [
            torch.randn((shape[1],), generator=gen, device=gen.device, dtype=torch.float32)
            for gen in generators
        ]
        return torch.stack(rows, dim=0).to(device=device, dtype=dtype)  # [B, A]

    @staticmethod
    def _gaussian_log_prob(
        sample: torch.Tensor,
        mean: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """Diagonal Gaussian log-density summed over action dimension ``[B]``."""
        diff = sample - mean  # [B, A]
        scaled = diff / sigma  # [B, A]
        log_sigma = torch.log(sigma)  # [B, A]
        per_dim = -0.5 * (scaled.pow(2) + _LOG_TWO_PI) - log_sigma  # [B, A]
        return per_dim.sum(dim=-1)  # [B]

    @staticmethod
    def _gaussian_entropy(sigma: torch.Tensor) -> torch.Tensor:
        """Diagonal Gaussian differential entropy summed over action dimension ``[B]``."""
        per_dim = 0.5 * (1.0 + _LOG_TWO_PI) + torch.log(sigma)  # [B, A]
        return per_dim.sum(dim=-1)  # [B]

    def sample_with_extras(
        self,
        obs: torch.Tensor,
        explore: bool = True,
        generators: list[torch.Generator] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Roll out the discrete-time flow chain and return ``(action, log_prob, extras)``.

        Args:
            obs: observation features with shape ``[B, O]``.
            explore: when ``True``, inject learned Gaussian noise and accumulate log-prob.
            generators: optional list of length ``B`` for deterministic sampling.

        Returns:
            ``(x_K [B, A], total_log_prob [B], {"chain": chain [B, K+1, A]})``.
        """
        if obs.ndim != 2:
            raise ValueError(f"Expected obs with shape [B, O], got {tuple(obs.shape)}")
        bsz = obs.size(0)
        device = obs.device
        dtype = torch.float32
        dt = 1.0 / self.num_steps

        if self.stochastic_init:
            x = self._sample_normal((bsz, self.act_dim), device, dtype, generators)  # [B, A]
        else:
            x = torch.zeros((bsz, self.act_dim), device=device, dtype=dtype)  # [B, A]

        chain_steps = [x]
        total_log_prob = torch.zeros((bsz,), device=device, dtype=dtype)  # [B]

        for step_idx in range(self.num_steps):
            t_k = torch.full((bsz,), step_idx * dt, device=device, dtype=dtype)  # [B]
            vel = self.base_actor.velocity(x, t_k, obs).float()  # [B, A]
            mu = x + vel * dt  # [B, A]
            if explore:
                sigma = self.noise_net(t_k, x, obs).float()  # [B, A]
                eps = self._sample_normal((bsz, self.act_dim), device, dtype, generators)  # [B, A]
                x_next = mu + sigma * eps  # [B, A]
                step_lp = self._gaussian_log_prob(x_next, mu, sigma)  # [B]
                total_log_prob = total_log_prob + step_lp  # [B]
            else:
                x_next = mu  # [B, A] deterministic ODE step
            chain_steps.append(x_next)
            x = x_next

        chain = torch.stack(chain_steps, dim=1)  # [B, K+1, A]
        return x, total_log_prob, {"chain": chain}

    def evaluate_chain(
        self,
        obs: torch.Tensor,
        chain: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiably recompute Markov-chain log-prob, entropy, and mean ``sigma``.

        Args:
            obs: observation features with shape ``[N, O]``.
            chain: saved denoising trajectory with shape ``[N, K+1, A]``.

        Returns:
            Tuple ``(log_prob [N], entropy [N], mean_sigma [scalar])``.
        """
        if obs.ndim != 2:
            raise ValueError(f"Expected obs with shape [N, O], got {tuple(obs.shape)}")
        expected_steps = self.num_steps + 1
        if chain.ndim != 3 or chain.shape != (obs.size(0), expected_steps, self.act_dim):
            raise ValueError(
                f"Expected chain with shape ({obs.size(0)}, {expected_steps}, {self.act_dim}), "
                f"got {tuple(chain.shape)}"
            )

        bsz = obs.size(0)
        device = obs.device
        dtype = torch.float32
        dt = 1.0 / self.num_steps

        total_log_prob = torch.zeros((bsz,), device=device, dtype=dtype)  # [N]
        total_entropy = torch.zeros((bsz,), device=device, dtype=dtype)  # [N]
        sigma_sum = torch.zeros((), device=device, dtype=dtype)  # scalar

        for step_idx in range(self.num_steps):
            x_k = chain[:, step_idx, :].to(device=device, dtype=dtype)  # [N, A]
            x_next = chain[:, step_idx + 1, :].to(device=device, dtype=dtype)  # [N, A]
            t_k = torch.full((bsz,), step_idx * dt, device=device, dtype=dtype)  # [N]
            vel = self.base_actor.velocity(x_k, t_k, obs).float()  # [N, A]
            mu = x_k + vel * dt  # [N, A]
            sigma = self.noise_net(t_k, x_k, obs).float()  # [N, A]
            step_lp = self._gaussian_log_prob(x_next, mu, sigma)  # [N]
            step_ent = self._gaussian_entropy(sigma)  # [N]
            total_log_prob = total_log_prob + step_lp  # [N]
            total_entropy = total_entropy + step_ent  # [N]
            sigma_sum = sigma_sum + sigma.mean()  # scalar

        mean_sigma = sigma_sum / self.num_steps  # scalar
        return total_log_prob, total_entropy, mean_sigma

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return deterministic ODE action ``x_K [B, A]`` without exploration noise."""
        action, _, _ = self.sample_with_extras(obs, explore=False)
        return action
