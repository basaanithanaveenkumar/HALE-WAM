"""ODE endpoint sampling wrapper for Reinforce Adjoint Matching (RAM)."""

from __future__ import annotations

import torch
from torch import nn


class RAMPolicy(nn.Module):
    """Samples clean action endpoints via standard Euler ODE integration.

    RAM requires no SDE rollout chains or stored transition log-probabilities,
    so :meth:`sample_with_extras` returns zero log-probs and an empty extras dict.
    """

    def __init__(
        self,
        actor: nn.Module,
        num_flow_steps: int | None = None,
        init_noise_std: float = 0.15,
    ) -> None:
        super().__init__()
        self.actor = actor
        default_steps = int(getattr(actor, "num_steps", 8))
        steps = default_steps if num_flow_steps is None else int(num_flow_steps)
        if steps < 1:
            raise ValueError(f"num_flow_steps must be >= 1, got {steps}.")
        if init_noise_std < 0.0:
            raise ValueError(f"init_noise_std must be >= 0.0, got {init_noise_std}.")
        self.num_flow_steps = steps
        self.init_noise_std = float(init_noise_std)

    def _sample_initial_noise(
        self,
        batch_size: int,
        act_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        explore: bool,
        generators: list[torch.Generator] | torch.Generator | None,
    ) -> torch.Tensor:
        """Draw ``x_0`` from ``N(0, init_noise_std^2 I)`` or zeros when deterministic."""
        if not explore or self.init_noise_std == 0.0:
            return torch.zeros((batch_size, act_dim), device=device, dtype=dtype)  # [B, A]
        if isinstance(generators, torch.Generator):
            z = torch.randn(
                (batch_size, act_dim), device=generators.device, dtype=torch.float32, generator=generators
            ).to(device=device, dtype=dtype)                                      # [B, A]
            return z * self.init_noise_std                                        # [B, A]
        if isinstance(generators, list):
            if len(generators) != batch_size:
                raise ValueError(
                    f"Expected {batch_size} generators, got {len(generators)}."
                )
            rows = [
                torch.randn((act_dim,), device=gen.device, dtype=torch.float32, generator=gen)
                for gen in generators
            ]
            return torch.stack(rows, dim=0).to(device=device, dtype=dtype) * self.init_noise_std  # [B, A]
        z = torch.randn((batch_size, act_dim), device=device, dtype=dtype)        # [B, A]
        return z * self.init_noise_std                                            # [B, A]

    def sample_with_extras(
        self,
        obs: torch.Tensor,
        explore: bool = True,
        generators: list[torch.Generator] | torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Integrate the flow ODE from ``t=0`` to ``t=1`` to produce clean actions.

        Args:
            obs: Conditioning observations ``[..., O]``.
            explore: If True, initialize ``x_0 ~ N(0, init_noise_std^2 I)``;
                otherwise start deterministically from zeros.
            generators: Optional single generator or per-item list of generators.

        Returns:
            Tuple ``(x_1 [..., A], log_prob zeros([...]), {})``.
        """
        leading = obs.shape[:-1]
        flat_obs = obs.reshape(-1, obs.shape[-1])             # [B, O]
        bsz = flat_obs.size(0)
        act_dim = int(self.actor.act_dim)
        x = self._sample_initial_noise(
            batch_size=bsz,
            act_dim=act_dim,
            device=flat_obs.device,
            dtype=flat_obs.dtype,
            explore=explore,
            generators=generators,
        )                                                     # [B, A]
        dt = 1.0 / self.num_flow_steps
        for step_idx in range(self.num_flow_steps):
            t_val = step_idx * dt
            t = torch.full((bsz,), t_val, device=flat_obs.device, dtype=flat_obs.dtype)  # [B]
            vel = self.actor.velocity(x, t, flat_obs)         # [B, A]
            x = x + vel * dt                                  # [B, A]
        x_1 = x.view(*leading, act_dim)                       # [..., A]
        log_prob = torch.zeros(leading, device=flat_obs.device, dtype=flat_obs.dtype)  # [...]
        return x_1, log_prob, {}

    def velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        obs: torch.Tensor,
    ) -> torch.Tensor:
        """Delegate velocity evaluation to the underlying flow actor."""
        return self.actor.velocity(x_t, t, obs)               # [B, A]

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action sampling ``obs [..., O] -> x_1 [..., A]``."""
        x_1, _, _ = self.sample_with_extras(obs, explore=False)
        return x_1
