"""The flow-matching action head: predicts the velocity field ``v(x_t, t, condition)``."""

from __future__ import annotations

import torch
from torch import nn

from Halo_VLA.nn.positional import SinusoidalTimeEmbedding


class FlowActionDecoder(nn.Module):
    """An MLP over the noisy action chunk, the flow time and the observation condition.

    Args:
        action_dim_flat: ``chunk_size * action_dim``.
        obs_dim: condition width.
        hidden_dim: MLP width.
        time_embed_dim: time embedding width.
    """

    def __init__(self, action_dim_flat: int, obs_dim: int, hidden_dim: int = 1024, time_embed_dim: int = 128) -> None:
        super().__init__()
        self.action_dim_flat = action_dim_flat
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        self.net = nn.Sequential(
            nn.Linear(action_dim_flat + time_embed_dim + obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim_flat),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """``x_t [B, A]``, ``t [B]``, ``cond [B, O]`` -> velocity ``[B, A]``."""
        # 1. Embed the flow time.
        time = self.time_embed(t)  # [B, T]
        # 2. Predict the velocity from everything concatenated.
        features = torch.cat([x_t, time, cond], dim=1)  # [B, A+T+O]
        return self.net(features)  # [B, A]
