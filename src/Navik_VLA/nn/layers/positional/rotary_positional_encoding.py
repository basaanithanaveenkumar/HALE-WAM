"""Rotary position embeddings (RoPE, Su et al., 2021, arXiv:2104.09864)."""

from __future__ import annotations

import torch

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.nn.layers.positional.positional_encoding import PositionalEncoding
from Navik_VLA.nn.layers.positional.registry import POSITIONAL_ENCODINGS


@POSITIONAL_ENCODINGS.register_module(name="rope")
class RotaryPositionalEncoding(PositionalEncoding):
    """Rotates pairs of query and key features by an angle that grows with the position.

    The dot product of a rotated query and key then depends on how far apart the two tokens
    are. There are no weights and no fixed maximum length.

    Args:
        head_dim: width of one attention head (even).
        theta: base of the frequencies; larger values rotate the slow pairs even more slowly.

    Raises:
        NavikVLAConfigError: when ``head_dim`` is odd.
    """

    def __init__(self, head_dim: int, theta: float = 10000.0, **_unused: object) -> None:
        super().__init__()
        if head_dim % 2:
            raise NavikVLAConfigError(f"RoPE needs an even head width, got {head_dim} (emb_dim / num_heads)")
        self.head_dim = head_dim
        self.theta = theta
        inverse = 1.0 / theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)  # [head_dim/2]
        self.register_buffer("inverse_frequency", inverse, persistent=False)

    def _angles(self, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Cosine and sine ``[length, head_dim]`` for positions ``0 .. length-1``."""
        positions = torch.arange(length, device=self.inverse_frequency.device, dtype=torch.float32)  # [S]
        angles = torch.outer(positions, self.inverse_frequency)  # [S, head_dim/2]
        angles = torch.cat([angles, angles], dim=-1)  # [S, head_dim]
        return angles.cos(), angles.sin()

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        """``(a, b) -> (-b, a)`` over the two halves of the last dimension."""
        first, second = x.chunk(2, dim=-1)
        return torch.cat([-second, first], dim=-1)

    def rotate(self, query: torch.Tensor, key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``query, key [B, H, S, head_dim]`` -> the same, rotated by position."""
        # 1. The angle of every position and feature pair.
        cos, sin = self._angles(query.shape[-2])  # [S, head_dim] each
        cos, sin = cos.to(query.dtype), sin.to(query.dtype)
        # 2. A 2-D rotation of each pair.
        query = query * cos + self._rotate_half(query) * sin  # [B, H, S, head_dim]
        key = key * cos + self._rotate_half(key) * sin  # [B, H, S, head_dim]
        return query, key
