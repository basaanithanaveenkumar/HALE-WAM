"""DiT conditioning block combining timestep, interval, and optional context embeddings."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS
from Navik_VLA.nn.layers.positional import ScalarTimestepEmbedder


@BLOCKS.register_module(name="dit_conditioning_block")
class DiTConditioningBlock(nn.Module):
    """Encodes diffusion timestep, optional MeanFlow interval, and optional context vector.

    Args:
        hidden_size: Output conditioning vector dimension matching DiT blocks.
        emb_dim: Input dimension of the optional context embedding.
        time_freq_dim: Frequency embedding width for scalar timestep and interval embedders.
    """

    input_ports = (
        PortSpec("t", ("B",), "floating"),
        PortSpec("context", ("B", "D_ctx"), "floating", optional=True),
        PortSpec("interval", ("B",), "floating", optional=True),
    )
    output_ports = (PortSpec("cond", ("B", "D"), "floating"),)

    def __init__(
        self,
        hidden_size: int,
        emb_dim: int,
        time_freq_dim: int = 256,
    ) -> None:
        super().__init__()
        self.time_embed = ScalarTimestepEmbedder(hidden_size, frequency_embedding_size=time_freq_dim)
        self.interval_embed = ScalarTimestepEmbedder(hidden_size, frequency_embedding_size=time_freq_dim)
        self.context_embed = nn.Linear(emb_dim, hidden_size)
        self.context_gate = nn.Linear(emb_dim, hidden_size)

    def forward(
        self,
        t: torch.Tensor,
        context: torch.Tensor | None = None,
        interval: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute conditioning vector ``[B, D]`` from ``t [B]`` and optional inputs."""
        interval = torch.zeros_like(t) if interval is None else interval  # [B]
        time = self.time_embed(t) + self.interval_embed(interval)         # [B, D]
        if context is None:
            return time                                                   # [B, D]
        gate = torch.sigmoid(self.context_gate(context))                  # [B, D]
        return gate * time + self.context_embed(context)                  # [B, D]
