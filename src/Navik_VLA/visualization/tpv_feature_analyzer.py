"""Mathematical diagnostics and 2D feature-map projections for TPV tri-planes."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# 8-color qualitative palette (Okabe-Ito inspired) [8, 3] in [0, 1] for K-means part maps.
_KMEANS_PALETTE = torch.tensor(
    [
        [0.12, 0.47, 0.71],
        [1.00, 0.50, 0.05],
        [0.17, 0.63, 0.17],
        [0.84, 0.15, 0.16],
        [0.58, 0.40, 0.74],
        [0.55, 0.34, 0.29],
        [0.89, 0.47, 0.76],
        [0.09, 0.75, 0.81],
    ],
    dtype=torch.float32,
)


class TpvFeatureAnalyzer:
    """Computes PCA, norm, cosine, K-means, RankMe, and 3D plane-balance diagnostics for TPV planes.

    Expects ``planes`` dict with ``"xy"`` ``[B, C, H, W]``, ``"xz"`` ``[B, C, D, H]``,
    and ``"yz"`` ``[B, C, W, D]`` on CPU in float32.
    """

    def __init__(self, kmeans_k: int = 8, kmeans_iters: int = 12) -> None:
        self.kmeans_k = kmeans_k
        self.kmeans_iters = kmeans_iters

    @staticmethod
    def _flatten_plane(plane: torch.Tensor) -> torch.Tensor:
        """Flatten ``[C, A, B]`` -> ``[A * B, C]``."""
        return plane.permute(1, 2, 0).reshape(-1, plane.size(0))

    @staticmethod
    def _clip_rgb_2_98(proj: torch.Tensor) -> torch.Tensor:
        """Clip ``[..., 3]`` per-channel to 2nd–98th percentile and scale to ``[0, 1]``."""
        flat = proj.reshape(-1, 3)
        q_low = torch.quantile(flat, 0.02, dim=0, keepdim=True)
        q_high = torch.quantile(flat, 0.98, dim=0, keepdim=True)
        span = (q_high - q_low).clamp(min=1e-6)
        return ((flat - q_low) / span).clamp(0.0, 1.0).reshape_as(proj)

    @staticmethod
    def _pca_project(tokens: torch.Tensor, basis: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Project ``[N, C]`` onto top-3 principal components -> ``([N, 3], (mean, V3))``."""
        if basis is None:
            mean = tokens.mean(dim=0, keepdim=True)  # [1, C]
            centered = tokens - mean
            _, _, vh = torch.linalg.svd(centered, full_matrices=False)
            v3 = vh[:3]  # [min(3, C), C]
            if v3.size(0) < 3:
                v3 = F.pad(v3, (0, 0, 0, 3 - v3.size(0)))
        else:
            mean, v3 = basis
            centered = tokens - mean
        proj = centered @ v3.t()  # [N, 3]
        return proj, (mean, v3)

    def joint_and_indep_pca(
        self, planes: dict[str, torch.Tensor], sample_idx: int = 0
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Compute joint PCA (shared basis across HW, DH, WD) and per-plane independent PCA.

        Returns:
            ``(joint_rgb_maps, indep_rgb_maps)`` where each value is ``[3, A, B]`` in ``[0, 1]``.
        """
        names = ("xy", "xz", "yz")
        flats = [self._flatten_plane(planes[n][sample_idx]) for n in names]
        joint_tokens = torch.cat(flats, dim=0)  # [HW + DH + WD, C]
        joint_proj, _ = self._pca_project(joint_tokens)
        joint_rgb = self._clip_rgb_2_98(joint_proj)

        joint_maps: dict[str, torch.Tensor] = {}
        indep_maps: dict[str, torch.Tensor] = {}
        offset = 0
        for name, flat in zip(names, flats):
            _, a, b = planes[name][sample_idx].shape
            n_tok = a * b
            joint_maps[name] = joint_rgb[offset : offset + n_tok].view(a, b, 3).permute(2, 0, 1).contiguous()
            offset += n_tok

            indep_proj, _ = self._pca_project(flat)
            indep_rgb = self._clip_rgb_2_98(indep_proj)
            indep_maps[name] = indep_rgb.view(a, b, 3).permute(2, 0, 1).contiguous()

        return joint_maps, indep_maps

    @staticmethod
    def l2_norm_maps(planes: dict[str, torch.Tensor], sample_idx: int = 0) -> dict[str, torch.Tensor]:
        """Per-cell L2 activation energy ``||f||_2`` -> ``[A, B]`` per plane."""
        return {name: planes[name][sample_idx].norm(dim=0) for name in ("xy", "xz", "yz")}

    def cross_plane_cosine(
        self, planes: dict[str, torch.Tensor], sample_idx: int = 0
    ) -> tuple[dict[str, torch.Tensor], tuple[int, int]]:
        """Query the peak-norm cell ``(h_0, w_0)`` on ``xy`` against all cells in ``xy, xz, yz``."""
        xy = planes["xy"][sample_idx]  # [C, H, W]
        norms = xy.norm(dim=0)  # [H, W]
        flat_idx = int(norms.argmax().item())
        h0, w0 = divmod(flat_idx, xy.size(2))
        query = F.normalize(xy[:, h0, w0].unsqueeze(0), dim=-1)  # [1, C]

        cos_maps: dict[str, torch.Tensor] = {}
        for name in ("xy", "xz", "yz"):
            p = planes[name][sample_idx]  # [C, A, B]
            toks = F.normalize(self._flatten_plane(p), dim=-1)  # [A*B, C]
            sim = (toks @ query.t()).squeeze(-1).view(p.size(1), p.size(2))  # [A, B]
            cos_maps[name] = sim
        return cos_maps, (h0, w0)

    def kmeans_maps(self, planes: dict[str, torch.Tensor], sample_idx: int = 0) -> dict[str, torch.Tensor]:
        """Cluster joint ``[HW; DH; WD]`` tokens into ``k`` discrete colors -> ``[3, A, B]``."""
        names = ("xy", "xz", "yz")
        flats = [self._flatten_plane(planes[n][sample_idx]) for n in names]
        tokens = F.normalize(torch.cat(flats, dim=0), dim=-1)  # [N, C]
        n = tokens.size(0)
        k = min(self.kmeans_k, n)
        # Deterministic evenly spaced initialization for reproducible epoch visuals.
        init_idx = torch.linspace(0, n - 1, steps=k).long()
        centroids = tokens[init_idx].clone()  # [k, C]
        labels = torch.zeros(n, dtype=torch.long)
        for _ in range(self.kmeans_iters):
            dists = torch.cdist(tokens, centroids)  # [N, k]
            labels = dists.argmin(dim=-1)
            for c_idx in range(k):
                mask = labels == c_idx
                if mask.any():
                    centroids[c_idx] = F.normalize(tokens[mask].mean(dim=0), dim=-1)

        palette = _KMEANS_PALETTE[:k]
        colors = palette[labels]  # [N, 3]
        out: dict[str, torch.Tensor] = {}
        offset = 0
        for name, flat in zip(names, flats):
            _, a, b = planes[name][sample_idx].shape
            n_tok = flat.size(0)
            out[name] = colors[offset : offset + n_tok].view(a, b, 3).permute(2, 0, 1).contiguous()
            offset += n_tok
        return out

    def volumetric_sweep(
        self, planes: dict[str, torch.Tensor], sample_idx: int = 0
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Materialize ``V[x, y, z] = T_xy[x, y] + T_xz[x, z] + T_yz[y, z]`` and extract Z-slices.

        Returns:
            ``(slice_energies, max_z_norm, std_z_norm)`` where each tensor is ``[X, Y]``.
        """
        t_xy = planes["xy"][sample_idx]  # [C, X, Y]
        t_xz = planes["xz"][sample_idx]  # [C, X, Z]
        t_yz = planes["yz"][sample_idx]  # [C, Y, Z]

        # Broadcast sum: [C, X, Y, Z]
        vol = t_xy.unsqueeze(-1) + t_xz.unsqueeze(2) + t_yz.unsqueeze(1)
        z = vol.size(-1)
        vol_norm = vol.norm(dim=0)  # [X, Y, Z]
        slice_indices = torch.linspace(0, max(0, z - 1), steps=min(4, z)).long().tolist()
        slices = [vol_norm[:, :, idx] for idx in slice_indices]
        max_z = vol_norm.max(dim=-1).values
        std_z = vol.std(dim=-1).norm(dim=0)
        return slices, max_z, std_z

    def compute_scalars_and_spectra(
        self,
        planes: dict[str, torch.Tensor],
        blank_planes: dict[str, torch.Tensor] | None = None,
    ) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
        """Compute BEV-laziness, height-axis D ratio, RankMe effective rank, SVD spectra, and variance decomposition."""
        scalars: dict[str, float] = {}
        spectra: dict[str, torch.Tensor] = {}

        mean_norms: dict[str, float] = {}
        var_totals: dict[str, float] = {}
        for name in ("xy", "xz", "yz"):
            p = planes[name]  # [B, C, A, B]
            mean_norms[name] = float(p.norm(dim=1).mean().item())
            var_totals[name] = float(p.var(dim=(0, 2, 3), unbiased=False).sum().item())

            # Singular value spectrum & RankMe effective rank over [B*A*B, C].
            mat = p.permute(0, 2, 3, 1).reshape(-1, p.size(1))
            mat = mat - mat.mean(dim=0, keepdim=True)
            s = torch.linalg.svdvals(mat)
            spectra[name] = torch.log10(s.clamp(min=1e-8))
            probs = (s / s.sum().clamp(min=1e-12)).clamp(min=1e-12)
            eff_rank = float(torch.exp(-(probs * probs.log()).sum()).item())
            scalars[f"tpv/effective_rank_{name}"] = eff_rank

            # Spatial vs. batch variance decomposition.
            spatial_std = float(p.std(dim=(2, 3), unbiased=False).mean().item())
            scalars[f"tpv/spatial_std_{name}"] = spatial_std
            if p.size(0) >= 2:
                batch_std = float(p.std(dim=0, unbiased=False).mean().item())
                scalars[f"tpv/batch_std_{name}"] = batch_std

        total_var = sum(var_totals.values()) + 1e-12
        for name in ("xy", "xz", "yz"):
            scalars[f"tpv/mean_norm_{name}"] = mean_norms[name]
            scalars[f"tpv/var_share_{name}"] = var_totals[name] / total_var

        # Height-axis (Z/D) variance ratio: std_Z / std_{X or Y}.
        t_xz = planes["xz"]  # [B, C, X, Z]
        std_z_xz = float(t_xz.std(dim=3, unbiased=False).mean().item())
        std_x_xz = float(t_xz.std(dim=2, unbiased=False).mean().item()) + 1e-8
        scalars["tpv/height_var_ratio_xz"] = std_z_xz / std_x_xz

        t_yz = planes["yz"]  # [B, C, Y, Z]
        std_z_yz = float(t_yz.std(dim=3, unbiased=False).mean().item())
        std_y_yz = float(t_yz.std(dim=2, unbiased=False).mean().item()) + 1e-8
        scalars["tpv/height_var_ratio_yz"] = std_z_yz / std_y_yz

        # Blank-input static-prior check: cosine similarity of plane energy/features vs blank frame.
        if blank_planes is not None:
            for name in ("xy", "xz", "yz"):
                a = planes[name][:1].flatten()
                b = blank_planes[name][:1].flatten()
                cos = float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
                scalars[f"tpv/blank_input_cos_{name}"] = cos

        return scalars, spectra

    @staticmethod
    def batch_similarity_matrix(planes: dict[str, torch.Tensor]) -> torch.Tensor | None:
        """Compute ``N x N`` cosine similarity across batch items using concatenated TPV tokens."""
        b = planes["xy"].size(0)
        if b < 2:
            return None
        vecs = torch.cat(
            [planes[n].reshape(b, -1) for n in ("xy", "xz", "yz")], dim=1
        )  # [B, D_total]
        vecs = F.normalize(vecs, dim=-1)
        return vecs @ vecs.t()  # [B, B]
