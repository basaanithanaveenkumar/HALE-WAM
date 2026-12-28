"""PCA projection and temporal channel stacking for DINOv2 latent flow matching."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import Tensor, nn


class DinoPcaProjector(nn.Module):
    """Layer-normalizes DINOv2 patch features and projects them to a compact PCA subspace.

    Optionally stacks ``temporal_stack`` consecutive frames along the channel dimension
    (e.g., ``4 * 128 = 512`` channels matching a 4x causal video VAE).
    """

    def __init__(
        self,
        in_dim: int = 384,
        out_dim: int = 128,
        temporal_stack: int = 1,
    ) -> None:
        super().__init__()
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError(f"in_dim and out_dim must be positive, got {in_dim}, {out_dim}")
        if out_dim > in_dim:
            raise ValueError(f"out_dim ({out_dim}) cannot exceed in_dim ({in_dim})")
        if temporal_stack < 1:
            raise ValueError(f"temporal_stack must be >= 1, got {temporal_stack}")

        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.temporal_stack = int(temporal_stack)
        self.out_channels = self.out_dim * self.temporal_stack

        self.register_buffer("mean", torch.zeros(self.in_dim, dtype=torch.float32))
        eye = torch.eye(self.out_dim, self.in_dim, dtype=torch.float32)  # (out_dim, in_dim)
        self.register_buffer("components", eye)

    @torch.no_grad()
    def fit(self, features: Tensor) -> None:
        """Fit orthonormal PCA basis via SVD on layer-normalized ``(..., in_dim)`` features."""
        flat = features.detach().float().reshape(-1, self.in_dim)  # (N, in_dim)
        normed = functional.layer_norm(flat, (self.in_dim,))  # (N, in_dim)
        mean = normed.mean(dim=0)  # (in_dim,)
        centered = normed - mean  # (N, in_dim)
        _, _, vt = torch.linalg.svd(centered, full_matrices=False)  # vt: (K, in_dim)
        k = min(self.out_dim, vt.shape[0])
        basis = torch.zeros(self.out_dim, self.in_dim, dtype=torch.float32, device=vt.device)  # (out_dim, in_dim)
        basis[:k] = vt[:k]
        self.mean.copy_(mean.to(device=self.mean.device, dtype=torch.float32))
        self.components.copy_(basis.to(device=self.components.device, dtype=torch.float32))

    def stack_temporal(self, latents: Tensor) -> Tensor:
        """Stack ``temporal_stack`` frames along channels: ``(B, F, C, H, W) -> (B, F//s, C*s, H, W)``."""
        batch, frames, channels, height, width = latents.shape
        if frames % self.temporal_stack != 0:
            raise ValueError(
                f"frame count ({frames}) must be divisible by temporal_stack ({self.temporal_stack})"
            )
        groups = frames // self.temporal_stack
        grouped = latents.reshape(batch, groups, self.temporal_stack, channels, height, width)  # (B, G, s, C, H, W)
        return grouped.reshape(batch, groups, self.temporal_stack * channels, height, width)  # (B, G, s*C, H, W)

    def forward(self, features: Tensor) -> Tensor:
        """Normalize and project ``(..., in_dim)`` features to ``(..., out_dim)`` PCA latents."""
        # Step 1: layer-normalize along the DINO feature dimension.
        normed = functional.layer_norm(features.float(), (self.in_dim,))  # (..., in_dim)
        # Step 2: center by the fitted training-set mean.
        centered = normed - self.mean.to(device=features.device, dtype=torch.float32)  # (..., in_dim)
        # Step 3: project onto the orthonormal PCA basis.
        projected = functional.linear(
            centered, self.components.to(device=features.device, dtype=torch.float32)
        )  # (..., out_dim)
        return projected.to(dtype=features.dtype)  # (..., out_dim)
