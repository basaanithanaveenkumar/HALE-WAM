"""Learnable per-step noise-injection network for ReinFlow."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class NoiseNetwork(nn.Module):
    """Maps ``(t, x_t, obs)`` to bounded per-action exploration std ``sigma`` in ``[sigma_min, sigma_max]``.

    The final layer is zero-initialized with its bias set to the logit corresponding to
    ``init_sigma`` so that exploration starts smoothly at a predictable scale.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 128,
        sigma_min: float = 0.01,
        sigma_max: float = 0.5,
        init_sigma: float = 0.1,
    ) -> None:
        super().__init__()
        if obs_dim <= 0 or act_dim <= 0 or hidden_dim <= 0:
            raise ValueError(
                f"obs_dim ({obs_dim}), act_dim ({act_dim}), and hidden_dim ({hidden_dim}) must be positive"
            )
        if not (0.0 < sigma_min < sigma_max):
            raise ValueError(
                f"Require 0 < sigma_min < sigma_max, got sigma_min={sigma_min}, sigma_max={sigma_max}"
            )
        if not (sigma_min <= init_sigma <= sigma_max):
            raise ValueError(
                f"init_sigma ({init_sigma}) must lie within [{sigma_min}, {sigma_max}]"
            )

        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dim = int(hidden_dim)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.init_sigma = float(init_sigma)

        in_dim = 1 + self.act_dim + self.obs_dim
        self.fc1 = nn.Linear(in_dim, self.hidden_dim)  # first hidden projection
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)  # second hidden projection
        self.out_proj = nn.Linear(self.hidden_dim, self.act_dim)  # raw noise logits
        self._init_output_bias()

    def _init_output_bias(self) -> None:
        """Initialize output head so initial predictions equal ``init_sigma``."""
        nn.init.zeros_(self.out_proj.weight)
        span = self.sigma_max - self.sigma_min
        frac = (self.init_sigma - self.sigma_min) / span
        frac = min(max(frac, 1e-4), 1.0 - 1e-4)  # avoid infinite logit at bounds
        bias_value = math.log(frac / (1.0 - frac))  # inverse sigmoid
        nn.init.constant_(self.out_proj.bias, bias_value)

    def forward(self, t: torch.Tensor, x_t: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Predict per-dimension noise std ``sigma [B, A]``.

        Args:
            t: flow time in ``[0, 1]`` with shape ``[B]`` or ``[B, 1]``.
            x_t: intermediate action state with shape ``[B, A]``.
            obs: conditioning observation features with shape ``[B, >=obs_dim]``.

        Returns:
            Bounded standard deviation tensor ``sigma`` of shape ``[B, A]``.
        """
        if x_t.ndim != 2 or x_t.size(-1) != self.act_dim:
            raise ValueError(f"Expected x_t with shape [B, {self.act_dim}], got {tuple(x_t.shape)}")
        if obs.ndim != 2 or obs.size(0) != x_t.size(0) or obs.size(-1) < self.obs_dim:
            raise ValueError(
                f"Expected obs with shape [{x_t.size(0)}, >={self.obs_dim}], got {tuple(obs.shape)}"
            )
        if t.ndim == 1:
            t_col = t.unsqueeze(-1)  # [B, 1]
        elif t.ndim == 2 and t.size(-1) == 1:
            t_col = t  # [B, 1]
        else:
            raise ValueError(f"Expected t with shape [B] or [B, 1], got {tuple(t.shape)}")
        if t_col.size(0) != x_t.size(0):
            raise ValueError(f"Batch mismatch: t has {t_col.size(0)}, x_t has {x_t.size(0)}")

        obs_cond = obs[:, : self.obs_dim].to(dtype=x_t.dtype, device=x_t.device)  # [B, obs_dim]
        t_feat = t_col.to(dtype=x_t.dtype, device=x_t.device)  # [B, 1]
        features = torch.cat([t_feat, x_t, obs_cond], dim=-1)  # [B, 1 + A + obs_dim]
        h = self.fc1(features)  # [B, hidden_dim]
        h = F.silu(h)  # activation: h * sigmoid(h)
        h = self.fc2(h)  # [B, hidden_dim]
        h = F.silu(h)  # activation: h * sigmoid(h)
        logits = self.out_proj(h)  # [B, A]
        gate = torch.sigmoid(logits)  # [B, A] in (0, 1)
        sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * gate  # [B, A]
        return sigma
