"""ACT-style Flow Matching Action Chunking Transformer decoder."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS
from Navik_VLA.nn.blocks import ACTFlowBlock
from Navik_VLA.nn.layers.positional import ScalarTimestepEmbedder

MIN_REMAINING = 0.05  # avoids division by zero when t -> 1


def _resolve_num_heads(hidden_dim: int, requested_heads: int) -> int:
    heads = max(1, min(requested_heads, hidden_dim))
    while heads > 1 and hidden_dim % heads != 0:
        heads -= 1
    return heads


@BLOCKS.register_module(name="flow_action_decoder")
class FlowActionDecoder(nn.Module):
    """Action Chunking Transformer (ACT) for continuous Flow Matching over action chunks.

    Embeds each future step in the noisy chunk ``[B, chunk_size, action_dim]``, adds learned
    chunk positional embeddings, applies ``num_layers`` of bidirectional self-attention +
    cross-attention to the VLM conditioning vector + AdaLN-Zero flow time ``t``, and projects
    back to a clean action chunk or velocity field ``[B, chunk_size * action_dim]``.

    Args:
        action_dim_flat: flattened chunk width ``chunk_size * action_dim``.
        obs_dim: width of conditioning embedding from ``<halo_action>``.
        hidden_dim: ACT transformer token width.
        time_embed_dim: sinusoidal frequency embedding dimension for flow time ``t``.
        prediction: ``"data"`` (predict clean chunk ``x_1``) or ``"velocity"`` (predict ``v``).
        chunk_size: number of future steps per chunk (inferred as ``1`` when omitted).
        action_dim: action vector size per step (inferred as ``action_dim_flat`` when omitted).
        num_layers: number of :class:`ACTFlowBlock` decoder layers.
        num_heads: attention heads per block (clamped to a divisor of ``hidden_dim``).
        mlp_ratio: MLP expansion factor inside each ACT block.
        dropout: dropout rate inside each ACT block.
    """

    input_ports = (
        PortSpec("x_t", ("B", "A_flat"), "floating"),
        PortSpec("t", ("B",), "floating"),
        PortSpec("obs_cond", ("...", "O"), "floating"),
        PortSpec("world_features", ("B", "M", "D_w"), "floating", optional=True),
    )
    output_ports = (PortSpec("actions", ("B", "A_flat"), "floating"),)

    def __init__(
        self,
        action_dim_flat: int,
        obs_dim: int,
        hidden_dim: int = 768,
        time_embed_dim: int = 128,
        prediction: str = "data",
        *,
        chunk_size: int | None = None,
        action_dim: int | None = None,
        num_layers: int = 4,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        world_feature_dim: int | None = None,
    ) -> None:
        super().__init__()
        if chunk_size is None and action_dim is None:
            chunk_size, action_dim = 1, action_dim_flat
        elif chunk_size is None:
            assert action_dim is not None and action_dim > 0 and action_dim_flat % action_dim == 0
            chunk_size = action_dim_flat // action_dim
        elif action_dim is None:
            assert chunk_size > 0 and action_dim_flat % chunk_size == 0
            action_dim = action_dim_flat // chunk_size
        elif chunk_size * action_dim != action_dim_flat:
            raise ValueError(
                f"chunk_size * action_dim ({chunk_size} * {action_dim}) != action_dim_flat ({action_dim_flat})"
            )

        self.action_dim_flat = action_dim_flat
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.time_embed_dim = time_embed_dim
        self.prediction = prediction
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.num_layers = num_layers
        self.num_heads = _resolve_num_heads(hidden_dim, num_heads)
        self.mlp_ratio = mlp_ratio
        self.dropout = dropout

        self.action_in_proj = nn.Linear(action_dim, hidden_dim)
        self.chunk_pos_embed = nn.Parameter(torch.zeros(1, chunk_size, hidden_dim))
        nn.init.normal_(self.chunk_pos_embed, std=0.02)

        self.obs_proj = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_embed = ScalarTimestepEmbedder(hidden_dim, frequency_embedding_size=time_embed_dim)

        self.blocks = nn.ModuleList(
            [
                ACTFlowBlock(hidden_dim, self.num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.action_out_proj = nn.Linear(hidden_dim, action_dim)
        self.world_feature_dim = world_feature_dim
        self.world_proj: nn.Linear | None = None
        if world_feature_dim is not None:
            self.world_proj = nn.Linear(int(world_feature_dim), hidden_dim)
            # Zero-init so Intermediate future-to-action coupling starts as a no-op.
            nn.init.zeros_(self.world_proj.weight)
            if self.world_proj.bias is not None:
                nn.init.zeros_(self.world_proj.bias)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        obs_cond: torch.Tensor,
        world_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``x_t [B, A_flat]``, ``t [B]``, ``obs_cond [B, O]`` -> ``[B, A_flat]``."""
        bsz = x_t.shape[0]
        # 1. Reshape noisy flat action chunk into per-step sequence [B, chunk_size, action_dim].
        x_seq = x_t.reshape(bsz, self.chunk_size, self.action_dim)  # [B, C, Da]
        tokens = self.action_in_proj(x_seq) + self.chunk_pos_embed  # [B, C, D]

        # 2. Build observation memory tokens ([B, 1, D] or [B, Q, D] cross-attention) and AdaLN-Zero condition.
        obs_emb = self.obs_proj(obs_cond)  # [B, D] or [B, Q, D]
        if obs_emb.dim() == 2:
            memory = obs_emb.unsqueeze(1)  # [B, 1, D]
            obs_pooled = obs_emb  # [B, D]
        else:
            memory = obs_emb  # [B, Q, D]
            obs_pooled = obs_emb.mean(dim=1)  # [B, D]
        if self.world_proj is not None and world_features is not None:
            world_mem = self.world_proj(world_features.to(dtype=obs_emb.dtype))  # [B, M, D]
            memory = torch.cat([memory, world_mem], dim=1)  # [B, Q + M, D]
        cond = self.time_embed(t) + obs_pooled  # [B, D]

        # 3. Run ACT bidirectional self-attention + observation/world cross-attention stack.
        for block in self.blocks:
            tokens = block(tokens, memory, cond)  # [B, C, D]

        # 4. Project back to flattened chunk [B, chunk_size * action_dim].
        out = self.action_out_proj(self.final_norm(tokens))  # [B, C, Da]
        return out.reshape(bsz, self.action_dim_flat)  # [B, A_flat]

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        obs_cond: torch.Tensor,
        world_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Velocity at ``t`` (``(x_1 - x_t) / (1 - t)`` when ``prediction == "data"``)."""
        output = self.forward(x_t, t, obs_cond, world_features=world_features)
        if self.prediction == "velocity":
            return output
        remaining = (1.0 - t).clamp(min=MIN_REMAINING).unsqueeze(-1)
        return (output - x_t) / remaining
