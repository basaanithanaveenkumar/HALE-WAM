"""Feature-space diagnostics for 2D -> 3D / BEV / Tri-Plane lifting (logged to TensorBoard)."""

from __future__ import annotations

import math

import torch


class LiftingMetrics:
    """Compute scalar diagnostics verifying that lifted 3D/BEV/tri-plane features stay informative.

    All metrics are computed under ``torch.no_grad()`` on detached fp32 tensors so logging
    never perturbs gradients or adds graph overhead.
    """

    @staticmethod
    def _plane_stats(
        tensor_2d: torch.Tensor, prefix: str = "lifting/", eps: float = 1e-6
    ) -> dict[str, torch.Tensor]:
        """Compute norm, std, effective rank, cosine similarity, entropy, and active fraction."""
        # Sanitize input - replace NaN/Inf with zeros
        tensor_2d = torch.nan_to_num(tensor_2d, nan=0.0, posinf=0.0, neginf=0.0)

        tokens = tensor_2d.flatten(2).transpose(1, 2)  # [B, M, C]
        _, m, _ = tokens.shape
        post_norm = tensor_2d.norm(dim=1).mean()
        post_std = tensor_2d.std(dim=(0, 2, 3), unbiased=False).mean()

        centered = tokens[0] - tokens[0].mean(dim=0, keepdim=True)  # [M, C]
        if torch.isfinite(centered).all():
            try:
                # MPS linalg.svd fails/warns when matrix exceeds 32 KB threadgroup memory.
                svd_input = centered.cpu() if centered.device.type == "mps" else centered
                svals = torch.linalg.svdvals(svd_input).to(centered.device)
                probs = svals.pow(2)
                probs = probs / (probs.sum() + eps)
                ent = -(probs * (probs + eps).log()).sum()
                effective_rank = ent.exp()
            except RuntimeError:
                effective_rank = centered.new_zeros(())
        else:
            effective_rank = centered.new_zeros(())

        normed = tokens[0] / (tokens[0].norm(dim=-1, keepdim=True) + eps)
        sim = normed @ normed.t()
        if m > 1:
            off_diag = (sim.sum() - sim.trace()) / (m * (m - 1))
        else:
            off_diag = sim.new_zeros(())

        cell_energy = tensor_2d.pow(2).sum(dim=1).mean(dim=0).reshape(-1)  # [M]
        e_probs = cell_energy / (cell_energy.sum() + eps)
        max_ent = math.log(max(m, 2))
        spatial_entropy = -(e_probs * (e_probs + eps).log()).sum() / max_ent
        active_fraction = (cell_energy > 0.1 * cell_energy.max().clamp(min=eps)).float().mean()

        return {
            f"{prefix}post_norm": post_norm,
            f"{prefix}post_std": post_std,
            f"{prefix}effective_rank": effective_rank,
            f"{prefix}token_cosine_sim": off_diag,
            f"{prefix}spatial_energy_entropy": spatial_entropy,
            f"{prefix}active_cell_fraction": active_fraction,
        }

    @staticmethod
    @torch.no_grad()
    def compute(pre_spatial: torch.Tensor, post_bev: torch.Tensor) -> dict[str, torch.Tensor]:
        """Measure pre-lift vs post-lift feature norms, rank, diversity, and spatial spread."""
        pre = pre_spatial.detach().float()
        post = post_bev.detach().float()
        eps = 1e-6

        pre_norm = pre.norm(dim=2).mean()
        stats = LiftingMetrics._plane_stats(post, prefix="lifting/", eps=eps)
        stats["lifting/pre_norm"] = pre_norm
        stats["lifting/norm_ratio"] = stats["lifting/post_norm"] / (pre_norm + eps)
        return stats

    @staticmethod
    @torch.no_grad()
    def compute_triplanes(
        pre_spatial: torch.Tensor, planes: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Measure overall + per-plane (xy, xz, yz) feature health and inter-plane diversity."""
        pre = pre_spatial.detach().float()
        eps = 1e-6
        pre_norm = pre.norm(dim=2).mean()

        detached = {name: p.detach().float() for name, p in planes.items()}
        all_tokens = torch.cat(
            [p.flatten(2).transpose(1, 2) for p in detached.values()], dim=1
        )  # [B, M_total, C]
        concat_map = all_tokens.transpose(1, 2).unsqueeze(-1)  # [B, C, M_total, 1]
        metrics = LiftingMetrics._plane_stats(concat_map, prefix="lifting/", eps=eps)
        metrics["lifting/pre_norm"] = pre_norm
        metrics["lifting/norm_ratio"] = metrics["lifting/post_norm"] / (pre_norm + eps)

        pooled = []
        for name, plane in detached.items():
            pstats = LiftingMetrics._plane_stats(plane, prefix=f"lifting/{name}_", eps=eps)
            metrics.update(pstats)
            vec = plane.mean(dim=(0, 2, 3))
            pooled.append(vec / (vec.norm() + eps))

        if len(pooled) >= 2:
            cos_sum = pre_norm.new_zeros(())
            pairs = 0
            for i in range(len(pooled)):
                for j in range(i + 1, len(pooled)):
                    cos_sum = cos_sum + (pooled[i] * pooled[j]).sum()
                    pairs += 1
            metrics["lifting/inter_plane_cosine_sim"] = cos_sum / max(pairs, 1)
        return metrics
