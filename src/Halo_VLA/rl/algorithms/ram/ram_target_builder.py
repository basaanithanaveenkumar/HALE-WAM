"""Analytic re-noising and reward-corrected velocity targets for RAM."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn


class RAMTargetBuilder:
    """Constructs stop-gradient reward-corrected flow velocity targets.

    In HALE-WAM's ``t: 0 -> 1`` flow convention, clean endpoints ``x_1`` are
    analytically re-noised via ``x_t = (1 - t) * eps + t * x_1`` with conditional
    velocity ``u_cond = x_1 - eps``. Positive normalized advantages tilt the target
    velocity from the frozen reference ``v_ref`` toward ``u_cond``.
    """

    def __init__(
        self,
        kl_beta: float = 1.0,
        target_mode: Literal["residual", "direct"] = "residual",
        t_min: float = 0.02,
        t_max: float = 0.98,
        num_time_samples: int = 4,
    ) -> None:
        if kl_beta <= 0.0:
            raise ValueError(f"kl_beta must be positive, got {kl_beta}.")
        if target_mode not in ("residual", "direct"):
            raise ValueError(
                f"target_mode must be 'residual' or 'direct', got {target_mode!r}."
            )
        if not (0.0 <= t_min < t_max <= 1.0):
            raise ValueError(
                f"Expected 0.0 <= t_min < t_max <= 1.0, got t_min={t_min}, t_max={t_max}."
            )
        if num_time_samples < 1:
            raise ValueError(
                f"num_time_samples must be >= 1, got {num_time_samples}."
            )
        self.kl_beta = float(kl_beta)
        self.target_mode = target_mode
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.num_time_samples = int(num_time_samples)

    def _validate_inputs(
        self,
        obs: torch.Tensor,
        x_1: torch.Tensor,
        advantage: torch.Tensor,
    ) -> None:
        """Verify batch shapes before repeating along the time-sample axis."""
        if obs.ndim != 2:
            raise ValueError(f"Expected obs with shape [B, O], got {tuple(obs.shape)}.")
        if x_1.ndim != 2:
            raise ValueError(f"Expected x_1 with shape [B, A], got {tuple(x_1.shape)}.")
        if advantage.ndim != 1:
            raise ValueError(
                f"Expected advantage with shape [B], got {tuple(advantage.shape)}."
            )
        bsz = obs.size(0)
        if x_1.size(0) != bsz or advantage.size(0) != bsz:
            raise ValueError(
                f"Batch size mismatch: obs={bsz}, x_1={x_1.size(0)}, "
                f"advantage={advantage.size(0)}."
            )

    def build(
        self,
        ref_actor: nn.Module,
        obs: torch.Tensor,
        x_1: torch.Tensor,
        advantage: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample ``(t, eps)`` pairs and compute reward-corrected velocity targets.

        Args:
            ref_actor: Frozen reference actor exposing ``velocity(x_t, t, obs)``.
            obs: Conditioning observations ``[B, O]``.
            x_1: Clean sampled action endpoints ``[B, A]``.
            advantage: Normalized episode advantages ``[B]``.
            generator: Optional RNG generator for deterministic re-noising.

        Returns:
            Tuple ``(obs_rep, x_t, t, v_target, v_ref)`` where ``N = B * M``:
            ``obs_rep [N, O]``, ``x_t [N, A]``, ``t [N]``, ``v_target [N, A]``,
            and ``v_ref [N, A]``.
        """
        self._validate_inputs(obs, x_1, advantage)
        m = self.num_time_samples
        obs_rep = obs.repeat_interleave(m, dim=0)            # [N, O]
        x_1_rep = x_1.repeat_interleave(m, dim=0)            # [N, A]
        adv_rep = advantage.repeat_interleave(m, dim=0)      # [N]
        num_samples = obs_rep.size(0)
        device = x_1.device
        dtype = x_1.dtype

        rng_device = generator.device if generator is not None else device
        u = torch.rand(
            (num_samples,), device=rng_device, dtype=torch.float32, generator=generator
        ).to(device=device, dtype=dtype)                                                 # [N]
        t = self.t_min + (self.t_max - self.t_min) * u                                   # [N]
        t_col = t.unsqueeze(-1)                                                          # [N, 1]
        eps = torch.randn(
            x_1_rep.shape, device=rng_device, dtype=torch.float32, generator=generator
        ).to(device=device, dtype=dtype)                                                 # [N, A]

        x_t = (1.0 - t_col) * eps + t_col * x_1_rep          # [N, A]
        u_cond = x_1_rep - eps                               # [N, A]

        with torch.no_grad():
            v_ref = ref_actor.velocity(x_t, t, obs_rep)      # [N, A]

        weight = (adv_rep / self.kl_beta).unsqueeze(-1)      # [N, 1]
        if self.target_mode == "residual":
            delta = u_cond - v_ref                           # [N, A] control-variate residual
            v_target = (v_ref + weight * delta).detach()     # [N, A]
        else:
            v_target = (v_ref + weight * u_cond).detach()    # [N, A]

        return obs_rep, x_t, t, v_target, v_ref.detach()
