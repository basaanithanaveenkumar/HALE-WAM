"""Embodiment-specific state/action encoders and velocity head for GR00T N1."""

from __future__ import annotations

import torch
from torch import nn


class EmbodimentAdapter(nn.Module):
    """Maps one robot embodiment's state and action space to/from the shared latent dim."""

    def __init__(self, state_dim: int, act_dim: int, hidden_dim: int) -> None:
        super().__init__()
        if state_dim <= 0 or act_dim <= 0 or hidden_dim <= 0:
            raise ValueError(
                f"state_dim, act_dim, hidden_dim must be > 0, "
                f"got ({state_dim}, {act_dim}, {hidden_dim})"
            )
        self.state_dim = int(state_dim)
        self.act_dim = int(act_dim)
        self.hidden_dim = int(hidden_dim)
        self.state_encoder = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(self.act_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.velocity_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.act_dim),
        )

    def encode_state(self, state: torch.Tensor) -> torch.Tensor:
        """Encode proprioceptive state ``[B, D_s]`` into latent token ``[B, H]``."""
        if state.ndim != 2 or state.size(-1) != self.state_dim:
            raise ValueError(
                f"state must have shape [B, {self.state_dim}], got {tuple(state.shape)}"
            )
        return self.state_encoder(state)  # [B, H]

    def encode_action(self, x_t: torch.Tensor) -> torch.Tensor:
        """Encode noisy action chunk ``[B, C, D_a]`` into tokens ``[B, C, H]``."""
        if x_t.ndim != 3 or x_t.size(-1) != self.act_dim:
            raise ValueError(
                f"x_t must have shape [B, C, {self.act_dim}], got {tuple(x_t.shape)}"
            )
        return self.action_encoder(x_t)  # [B, C, H]

    def decode_velocity(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project transformer action tokens ``[B, C, H]`` to velocity ``[B, C, D_a]``."""
        if hidden.ndim != 3 or hidden.size(-1) != self.hidden_dim:
            raise ValueError(
                f"hidden must have shape [B, C, {self.hidden_dim}], got {tuple(hidden.shape)}"
            )
        return self.velocity_head(hidden)  # [B, C, D_a]

    def forward(
        self,
        state: torch.Tensor,
        x_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode both state ``[B, D_s]`` and noisy action chunk ``[B, C, D_a]``."""
        state_tok = self.encode_state(state)  # [B, H]
        act_tok = self.encode_action(x_t)  # [B, C, H]
        return state_tok, act_tok
