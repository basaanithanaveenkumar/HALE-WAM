"""Feature-space diagnostics for 2D -> 3D / BEV lifting (logged to TensorBoard)."""

from __future__ import annotations

import math

import torch


class LiftingMetrics:
    """Compute scalar diagnostics verifying that lifted 3D/BEV features stay informative.

    All metrics are computed under ``torch.no_grad()`` on detached fp32 tensors so logging
    never perturbs gradients or adds graph overhead.
    """

    @staticmethod
    @torch.no_grad()
    def compute(pre_spatial: torch.Tensor, post_bev: torch.Tensor) -> dict[str, torch.Tensor]:
        """Measure pre-lift vs post-lift feature norms, rank, diversity, and spatial spread.

        Args:
            pre_spatial: ``[B, N_cam, C_in, H, W]`` 2D backbone feature maps.
            post_bev: ``[B, C_out, X, Y]`` lifted BEV feature map.

        Returns:
            Dictionary of scalar tensors keyed with ``lifting/`` prefix.
        """
        pre = pre_spatial.detach().float()
        post = post_bev.detach().float()
        eps = 1e-6

        pre_norm = pre.norm(dim=2).mean()
        post_norm = post.norm(dim=1).mean()
        norm_ratio = post_norm / (pre_norm + eps)
        post_std = post.std(dim=(0, 2, 3), unbiased=False).mean()

        # Flatten spatial cells -> [B, X*Y, C_out]
        tokens = post.flatten(2).transpose(1, 2)  # [B, M, C]
        b, m, c = tokens.shape

        # Effective rank via singular values of the first sample's centered cell-feature matrix.
        centered = tokens[0] - tokens[0].mean(dim=0, keepdim=True)  # [M, C]
        if torch.isfinite(centered).all():
            try:
                svals = torch.linalg.svdvals(centered)
                probs = svals.pow(2)
                probs = probs / (probs.sum() + eps)
                ent = -(probs * (probs + eps).log()).sum()
                effective_rank = ent.exp()
            except RuntimeError:
                effective_rank = centered.new_zeros(())
        else:
            effective_rank = centered.new_zeros(())

        # Mean off-diagonal cosine similarity across spatial cells (near 1.0 => spatial collapse).
        normed = tokens[0] / (tokens[0].norm(dim=-1, keepdim=True) + eps)
        sim = normed @ normed.t()
        if m > 1:
            off_diag = (sim.sum() - sim.trace()) / (m * (m - 1))
        else:
            off_diag = sim.new_zeros(())

        # Spatial energy distribution across the (X, Y) BEV grid.
        cell_energy = post.pow(2).sum(dim=1).mean(dim=0).reshape(-1)  # [M]
        e_probs = cell_energy / (cell_energy.sum() + eps)
        max_ent = math.log(max(m, 2))
        spatial_entropy = -(e_probs * (e_probs + eps).log()).sum() / max_ent
        active_fraction = (cell_energy > 0.1 * cell_energy.max().clamp(min=eps)).float().mean()

        return {
            "lifting/pre_norm": pre_norm,
            "lifting/post_norm": post_norm,
            "lifting/norm_ratio": norm_ratio,
            "lifting/post_std": post_std,
            "lifting/effective_rank": effective_rank,
            "lifting/token_cosine_sim": off_diag,
            "lifting/spatial_energy_entropy": spatial_entropy,
            "lifting/active_cell_fraction": active_fraction,
        }
