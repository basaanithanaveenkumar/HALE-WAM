"""Hierarchical pi0.5 policy with discrete subtask head and flow action expert."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from Halo_VLA.rl.algorithms.pi05.pi05_config import Pi05Config
from Halo_VLA.rl.registry import ALGORITHMS


def _sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Compute sinusoidal timestep embeddings for flow time ``t [B]``."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
    )  # [half]
    args = t[:, None] * freqs[None, :]  # [B, half]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # [B, 2 * half]
    if emb.size(-1) < dim:
        emb = F.pad(emb, (0, dim - emb.size(-1)))  # [B, dim]
    return emb  # [B, dim]


class Pi05SubtaskFlowPolicy(nn.Module):
    """Two-stage pi0.5 policy: semantic subtask head + subtask-conditioned flow expert.

    The high-level head predicts discrete subtask logits ``[B, V]`` from ``obs``.
    The low-level flow expert predicts velocity ``v(x_t, t, obs, subtask_emb)``
    to integrate noisy action samples from ``t = 0`` to ``t = 1``.
    """

    def __init__(self, config: Pi05Config | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else Pi05Config()
        c = self.config
        self.obs_dim = int(c.obs_dim)
        self.act_dim = int(c.act_dim)
        self.subtask_vocab_size = int(c.subtask_vocab_size)
        self.hidden_dim = int(c.hidden_dim)
        self.num_steps = int(c.num_flow_steps)
        self.obs_encoder = nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.subtask_head = nn.Linear(self.hidden_dim, self.subtask_vocab_size)
        self.subtask_embedding = nn.Embedding(self.subtask_vocab_size, self.hidden_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.action_proj = nn.Linear(self.act_dim, self.hidden_dim)
        self.flow_mlp = nn.Sequential(
            nn.Linear(self.hidden_dim * 4, self.hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.act_dim),
        )

    def _validate_obs(self, obs: torch.Tensor) -> None:
        """Validate observation tensor rank and trailing feature dimension."""
        if obs.ndim != 2 or obs.size(-1) != self.obs_dim:
            raise ValueError(f"obs must have shape [B, {self.obs_dim}], got {tuple(obs.shape)}")

    def _resolve_subtask_emb(
        self,
        obs_feat: torch.Tensor,
        subtask_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return subtask embedding ``[B, H]`` from IDs or predicted subtask distribution."""
        if subtask_ids is not None:
            if subtask_ids.ndim != 1 or subtask_ids.size(0) != obs_feat.size(0):
                raise ValueError(
                    f"subtask_ids must have shape [{obs_feat.size(0)}], "
                    f"got {tuple(subtask_ids.shape)}"
                )
            if (subtask_ids < 0).any() or (subtask_ids >= self.subtask_vocab_size).any():
                raise ValueError(
                    f"subtask_ids must be in [0, {self.subtask_vocab_size - 1}]"
                )
            emb = self.subtask_embedding(subtask_ids)  # [B, H]
        else:
            logits = self.subtask_head(obs_feat)  # [B, V]
            probs = F.softmax(logits, dim=-1)  # [B, V]
            emb = probs @ self.subtask_embedding.weight  # [B, H]
        if self.config.stop_grad_subtask_to_flow:
            emb = emb.detach()  # [B, H]
        return emb  # [B, H]

    def predict_subtask(self, obs: torch.Tensor) -> torch.Tensor:
        """Predict high-level semantic subtask logits ``[B, V]`` from ``obs``."""
        self._validate_obs(obs)
        obs_feat = self.obs_encoder(obs)  # [B, H]
        logits = self.subtask_head(obs_feat)  # [B, V]
        return logits  # [B, V]

    def velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        obs: torch.Tensor,
        subtask_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict flow velocity ``[B, A]`` conditioned on obs and semantic subtask."""
        self._validate_obs(obs)
        bsz = obs.size(0)
        if x_t.ndim != 2 or x_t.shape != (bsz, self.act_dim):
            raise ValueError(f"x_t must have shape [{bsz}, {self.act_dim}], got {tuple(x_t.shape)}")
        if t.ndim != 1 or t.size(0) != bsz:
            raise ValueError(f"t must have shape [{bsz}], got {tuple(t.shape)}")
        obs_feat = self.obs_encoder(obs)  # [B, H]
        sub_emb = self._resolve_subtask_emb(obs_feat, subtask_ids)  # [B, H]
        t_sin = _sinusoidal_time_embedding(t, self.hidden_dim)  # [B, H]
        t_feat = self.time_mlp(t_sin)  # [B, H]
        x_feat = self.action_proj(x_t)  # [B, H]
        fused = torch.cat([x_feat, t_feat, obs_feat, sub_emb], dim=-1)  # [B, 4H]
        vel = self.flow_mlp(fused)  # [B, A]
        return vel  # [B, A]

    def sample_action(
        self,
        obs: torch.Tensor,
        subtask_ids: torch.Tensor | None = None,
        num_steps: int | None = None,
    ) -> torch.Tensor:
        """Sample an action ``[B, A]`` by Euler-integrating the flow from ``t=0`` to ``1``."""
        self._validate_obs(obs)
        steps = self.num_steps if num_steps is None else int(num_steps)
        if steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {steps}")
        bsz = obs.size(0)
        chosen_ids = subtask_ids
        if chosen_ids is None:
            logits = self.predict_subtask(obs)  # [B, V]
            chosen_ids = logits.argmax(dim=-1)  # [B]
        x = torch.zeros((bsz, self.act_dim), device=obs.device, dtype=obs.dtype)  # [B, A]
        dt = 1.0 / steps
        for step_idx in range(steps):
            t = torch.full((bsz,), step_idx * dt, device=obs.device, dtype=obs.dtype)  # [B]
            vel = self.velocity(x, t, obs, subtask_ids=chosen_ids)  # [B, A]
            x = x + vel * dt  # [B, A]
        return x  # [B, A]

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Run hierarchical subtask prediction followed by deterministic flow sampling."""
        return self.sample_action(obs)  # [B, A]


ALGORITHMS.register_module(name="pi05")(Pi05SubtaskFlowPolicy)
