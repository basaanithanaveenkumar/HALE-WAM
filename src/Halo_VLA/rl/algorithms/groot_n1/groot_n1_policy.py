"""GR00T N1 dual-system policy with cross-embodiment adapters and Flow DiT."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from Halo_VLA.rl.algorithms.groot_n1.embodiment_adapter import EmbodimentAdapter
from Halo_VLA.rl.algorithms.groot_n1.groot_n1_config import GrootN1Config
from Halo_VLA.rl.registry import ALGORITHMS


def _sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Compute sinusoidal flow-time embeddings for ``t [B]``."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
    )  # [half]
    args = t[:, None] * freqs[None, :]  # [B, half]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # [B, 2 * half]
    if emb.size(-1) < dim:
        emb = F.pad(emb, (0, dim - emb.size(-1)))  # [B, dim]
    return emb  # [B, dim]


class GrootN1Policy(nn.Module):
    """System-2 VLM token conditioning cross-attending into a System-1 Flow DiT.

    Each robot embodiment uses its own :class:`EmbodimentAdapter` while sharing
    the VLM projection and transformer decoder backbone.
    """

    def __init__(self, config: GrootN1Config | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else GrootN1Config()
        c = self.config
        self.vlm_dim = int(c.vlm_dim)
        self.hidden_dim = int(c.hidden_dim)
        self.chunk_size = int(c.chunk_size)
        self.num_steps = int(c.num_flow_steps)
        self.adapters = nn.ModuleDict(
            {
                name: EmbodimentAdapter(state_dim, act_dim, self.hidden_dim)
                for name, (state_dim, act_dim) in c.embodiment_dims.items()
            }
        )
        self.vlm_proj = nn.Linear(self.vlm_dim, self.hidden_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.chunk_pos_emb = nn.Parameter(torch.randn(1, self.chunk_size, self.hidden_dim) * 0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=self.hidden_dim,
            nhead=c.num_heads,
            dim_feedforward=self.hidden_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=c.num_layers)
        self.norm = nn.LayerNorm(self.hidden_dim)

    def _get_adapter(self, embodiment: str) -> EmbodimentAdapter:
        """Look up the embodiment adapter or raise an actionable ``ValueError``."""
        if embodiment not in self.adapters:
            known = ", ".join(sorted(self.adapters.keys()))
            raise ValueError(f"Unknown embodiment '{embodiment}'. Expected one of: {known}")
        return self.adapters[embodiment]  # type: ignore[return-value]

    def velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        vlm_tokens: torch.Tensor,
        state: torch.Tensor,
        embodiment: str,
    ) -> torch.Tensor:
        """Predict action chunk velocity ``[B, C, D_a]`` for the given embodiment."""
        adapter = self._get_adapter(embodiment)
        if vlm_tokens.ndim != 3 or vlm_tokens.size(-1) != self.vlm_dim:
            raise ValueError(
                f"vlm_tokens must have shape [B, S, {self.vlm_dim}], got {tuple(vlm_tokens.shape)}"
            )
        bsz, chunk_len, _ = x_t.shape
        if chunk_len != self.chunk_size:
            raise ValueError(
                f"x_t chunk length must equal {self.chunk_size}, got {chunk_len}"
            )
        if t.ndim != 1 or t.size(0) != bsz:
            raise ValueError(f"t must have shape [{bsz}], got {tuple(t.shape)}")
        state_tok, act_tok = adapter(state, x_t)  # [B, H], [B, C, H]
        act_tok = act_tok + self.chunk_pos_emb  # [B, C, H]
        vlm_tok = self.vlm_proj(vlm_tokens)  # [B, S, H]
        t_tok = self.time_mlp(_sinusoidal_time_embedding(t, self.hidden_dim))  # [B, H]
        memory = torch.cat([vlm_tok, state_tok.unsqueeze(1), t_tok.unsqueeze(1)], dim=1)  # [B, S+2, H]
        hidden = self.decoder(tgt=act_tok, memory=memory)  # [B, C, H]
        hidden = self.norm(hidden)  # [B, C, H]
        return adapter.decode_velocity(hidden)  # [B, C, D_a]

    def compute_cfm_loss(
        self,
        vlm_tokens: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
        embodiment: str,
    ) -> torch.Tensor:
        """Compute conditional flow-matching MSE loss for one embodiment batch."""
        bsz = actions.size(0)
        x_0 = torch.randn_like(actions)  # [B, C, D_a]
        t = torch.rand((bsz,), device=actions.device, dtype=actions.dtype)  # [B]
        x_t = (1.0 - t[:, None, None]) * x_0 + t[:, None, None] * actions  # [B, C, D_a]
        target_v = actions - x_0  # [B, C, D_a]
        pred_v = self.velocity(x_t, t, vlm_tokens, state, embodiment)  # [B, C, D_a]
        return F.mse_loss(pred_v, target_v)  # []

    def sample_chunk(
        self,
        vlm_tokens: torch.Tensor,
        state: torch.Tensor,
        embodiment: str,
        num_steps: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample an action chunk ``[B, C, D_a]`` via Euler ODE integration."""
        adapter = self._get_adapter(embodiment)
        steps = self.num_steps if num_steps is None else int(num_steps)
        if steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {steps}")
        bsz = state.size(0)
        shape = (bsz, self.chunk_size, adapter.act_dim)
        x = torch.randn(shape, generator=generator, device=state.device, dtype=state.dtype)  # [B, C, D_a]
        dt = 1.0 / steps
        for step_idx in range(steps):
            t = torch.full((bsz,), step_idx * dt, device=state.device, dtype=state.dtype)  # [B]
            vel = self.velocity(x, t, vlm_tokens, state, embodiment)  # [B, C, D_a]
            x = x + vel * dt  # [B, C, D_a]
        return x  # [B, C, D_a]

    def forward(
        self,
        vlm_tokens: torch.Tensor,
        state: torch.Tensor,
        embodiment: str,
    ) -> torch.Tensor:
        """Sample an action chunk for the requested robot embodiment."""
        return self.sample_chunk(vlm_tokens, state, embodiment)  # [B, C, D_a]


ALGORITHMS.register_module(name="groot_n1")(GrootN1Policy)
