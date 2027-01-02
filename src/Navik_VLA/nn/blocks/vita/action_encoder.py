"""The target latent ``z1``: a chunk of demonstrated actions compressed to one vector."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.core.exceptions import ModelInputError


class ActionEncoder(nn.Module):
    """Stride-2 1-D convolutions over time, then one linear layer. Used in training only.

    Args:
        horizon: actions per chunk.
        action_dim: values per action.
        latent_dim: size of ``z1``.
        hidden_dim: convolution channels.
        num_layers: convolution stages; each halves the time axis.
    """

    def __init__(
        self,
        horizon: int,
        action_dim: int,
        latent_dim: int,
        hidden_dim: int = 512,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.horizon, self.action_dim = horizon, action_dim
        layers: list[nn.Module] = []
        channels, length = action_dim, horizon
        for _ in range(num_layers):
            layers += [
                nn.Conv1d(channels, hidden_dim, kernel_size=5, stride=2, padding=2),
                nn.ReLU(),
            ]
            channels, length = hidden_dim, (length + 1) // 2
        self.encoder = nn.Sequential(*layers)
        self.latent_projection = nn.Linear(hidden_dim * length, latent_dim)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d)):
                nn.init.orthogonal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self, actions: torch.Tensor, action_is_pad: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``actions [B, H, A]``, ``action_is_pad [B, H]`` -> ``z1 [B, Z]``.

        Raises:
            ModelInputError: when the chunk has another shape.
        """
        if actions.ndim != 3 or actions.shape[1:] != (self.horizon, self.action_dim):
            raise ModelInputError(
                f"actions must be [B, {self.horizon}, {self.action_dim}], got {tuple(actions.shape)}"
            )
        # 1. Padded steps carry no information.
        if action_is_pad is not None:
            actions = actions.masked_fill(action_is_pad.unsqueeze(-1), 0.0)  # [B, H, A]
        # 2. Convolve along time, which halves the length at every stage.
        features = self.encoder(actions.transpose(1, 2))  # [B, C, H / 2^layers]
        # 3. Flatten into the latent.
        return self.latent_projection(features.flatten(1))  # [B, Z]
