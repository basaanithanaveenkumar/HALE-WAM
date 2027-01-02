"""Pure-PyTorch visualizers for TPV 2D strips, 3D intersecting planes, spectra, and saliency."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from Navik_VLA.nn.models.vision_encoders import encode_spatial_features
from Navik_VLA.visualization.encoder_attention_visualizer import EncoderAttentionVisualizer


class Tpv3DRenderer:
    """Renders TPV diagnostic panels into ``[3, H, W]`` CPU float tensors in ``[0, 1]``."""

    @staticmethod
    def _resize_rgb(rgb: torch.Tensor, target_hw: tuple[int, int], mode: str = "nearest") -> torch.Tensor:
        """Resize ``[3, A, B]`` -> ``[3, H, W]``."""
        return F.interpolate(
            rgb.unsqueeze(0), size=target_hw, mode=mode, align_corners=False if mode == "bilinear" else None
        )[0].clamp(0.0, 1.0)

    def render_rgb_strip(
        self, rgb_input: torch.Tensor, plane_rgbs: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Stack ``[Input RGB | XY | XZ | YZ]`` -> ``[3, H, 4 * W]``."""
        target_hw = (rgb_input.size(1), rgb_input.size(2))
        panels = [rgb_input]
        for name in ("xy", "xz", "yz"):
            panels.append(self._resize_rgb(plane_rgbs[name], target_hw, mode="nearest"))
        return torch.cat(panels, dim=2)

    def render_heatmap_strip(
        self,
        rgb_input: torch.Tensor,
        plane_maps: dict[str, torch.Tensor],
        fixed_range: tuple[float, float] | None = None,
    ) -> torch.Tensor:
        """Stack ``[Input RGB | XY | XZ | YZ]`` heatmaps -> ``[3, H, 4 * W]``."""
        target_hw = (rgb_input.size(1), rgb_input.size(2))
        panels = [rgb_input]
        for name in ("xy", "xz", "yz"):
            m = plane_maps[name]
            if fixed_range is not None:
                lo, hi = fixed_range
                m = ((m - lo) / max(hi - lo, 1e-6)).clamp(0.0, 1.0)
            panels.append(EncoderAttentionVisualizer.colorize(m, target_hw))
        return torch.cat(panels, dim=2)

    def render_volumetric_sweep(
        self,
        rgb_input: torch.Tensor,
        slices: list[torch.Tensor],
        max_d: torch.Tensor,
        std_d: torch.Tensor,
    ) -> torch.Tensor:
        """Render ``[Input RGB | z0..z3 | max_d | std_d]`` volumetric sweep."""
        target_hw = (rgb_input.size(1), rgb_input.size(2))
        panels = [rgb_input]
        for s in [*slices, max_d, std_d]:
            panels.append(EncoderAttentionVisualizer.colorize(s, target_hw))
        return torch.cat(panels, dim=2)

    @staticmethod
    def render_intersecting_3d_planes(
        plane_rgbs: dict[str, torch.Tensor], canvas_size: int = 256
    ) -> torch.Tensor:
        """Render the three orthogonal planes intersecting at origin in an isometric 3D view."""
        canvas = torch.full((3, canvas_size, canvas_size), 0.08, dtype=torch.float32)
        cx, cy = canvas_size * 0.5, canvas_size * 0.52
        scale = canvas_size * 0.34

        def _project(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # Standard isometric projection: x -> down-left, y -> down-right, z -> up.
            u = cx + scale * (y - x) * 0.866
            v = cy + scale * ((x + y) * 0.5 - z)
            return u.long().clamp(0, canvas_size - 1), v.long().clamp(0, canvas_size - 1)

        def _paint(rgb: torch.Tensor, gx: torch.Tensor, gy: torch.Tensor, gz: torch.Tensor) -> None:
            # Upsample plane slightly for crisp rasterization without holes.
            up = F.interpolate(rgb.unsqueeze(0), size=(64, 64), mode="bilinear", align_corners=False)[0]
            a_vals = torch.linspace(-1.0, 1.0, 64)
            b_vals = torch.linspace(-1.0, 1.0, 64)
            aa, bb = torch.meshgrid(a_vals, b_vals, indexing="ij")
            x, y, z = gx(aa, bb), gy(aa, bb), gz(aa, bb)
            pu, pv = _project(x, y, z)
            canvas[:, pv, pu] = up.clamp(0.0, 1.0)

        # Paint back-to-front: XZ [3, X, Z], YZ [3, Y, Z], then XY [3, X, Y].
        _paint(plane_rgbs["xz"], lambda x, z: x, lambda x, z: torch.zeros_like(x), lambda x, z: z)
        _paint(plane_rgbs["yz"], lambda y, z: torch.zeros_like(y), lambda y, z: y, lambda y, z: z)
        _paint(plane_rgbs["xy"], lambda x, y: x, lambda x, y: y, lambda x, y: torch.zeros_like(x))
        return canvas

    @staticmethod
    def render_svd_spectrum(
        spectra: dict[str, torch.Tensor], width: int = 256, height: int = 160
    ) -> torch.Tensor:
        """Render ``log10(sigma_i)`` curves for ``xy`` (blue), ``xz`` (orange), ``yz`` (green)."""
        canvas = torch.full((3, height, width), 0.08, dtype=torch.float32)
        all_vals = torch.cat(list(spectra.values()))
        y_min = float(all_vals.min().item())
        y_max = float(all_vals.max().item())
        span = max(y_max - y_min, 1e-4)

        colors = {
            "xy": torch.tensor([0.25, 0.65, 1.0]),
            "xz": torch.tensor([1.0, 0.55, 0.15]),
            "yz": torch.tensor([0.30, 0.85, 0.40]),
        }
        pad = 12
        for name, spec in spectra.items():
            n = spec.numel()
            if n < 2:
                continue
            xs = torch.linspace(pad, width - 1 - pad, steps=n).long()
            ys = (height - 1 - pad - ((spec - y_min) / span) * (height - 1 - 2 * pad)).long().clamp(0, height - 1)
            col = colors[name].view(3, 1)
            for idx in range(n - 1):
                steps = max(2, int(abs(int(xs[idx + 1] - xs[idx])) + abs(int(ys[idx + 1] - ys[idx]))))
                lx = torch.linspace(float(xs[idx]), float(xs[idx + 1]), steps).long()
                ly = torch.linspace(float(ys[idx]), float(ys[idx + 1]), steps).long()
                canvas[:, ly, lx] = col
        return canvas

    @staticmethod
    def render_similarity_matrix(sim: torch.Tensor, size: int = 160) -> torch.Tensor:
        """Render ``[N, N]`` cosine similarity matrix in ``[-1, 1]`` -> ``[3, size, size]``."""
        normed = ((sim + 1.0) * 0.5).clamp(0.0, 1.0)
        return EncoderAttentionVisualizer.colorize(normed, (size, size))

    @staticmethod
    def render_gradient_saliency(
        vision: torch.nn.Module,
        lifter: torch.nn.Module,
        image: torch.Tensor,
        intrinsics: torch.Tensor | None = None,
        cam_to_ego: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Compute ``||d T_plane[peak] / d I_rgb||`` for ``xy, xz, yz`` and overlay on RGB."""
        img = image[:1].detach().clone().requires_grad_(True)
        with torch.enable_grad():
            spatial = encode_spatial_features(vision, img)
            lift_out = lifter(
                spatial.unsqueeze(1), intrinsics=intrinsics, cam_to_ego=cam_to_ego
            )
            if not lift_out.planes:
                return None
            rgb_vis = image[0].detach().float().cpu()
            rgb_vis = (rgb_vis - rgb_vis.min()) / (rgb_vis.max() - rgb_vis.min() + 1e-6)
            target_hw = (rgb_vis.size(1), rgb_vis.size(2))
            panels = [rgb_vis]

            plane_names = ("xy", "xz", "yz")
            for idx, name in enumerate(plane_names):
                plane = lift_out.planes.get(name)
                if plane is None:
                    panels.append(torch.zeros_like(rgb_vis))
                    continue
                energy = plane[0].norm(dim=0)  # [A, B]
                flat_idx = int(energy.argmax().item())
                a_idx, b_idx = divmod(flat_idx, energy.size(1))
                scalar = energy[a_idx, b_idx]
                grad = torch.autograd.grad(
                    scalar,
                    img,
                    retain_graph=(idx < len(plane_names) - 1),
                    allow_unused=True,
                )[0]
                if grad is None:
                    panels.append(rgb_vis)
                    continue
                sal = grad[0].detach().float().abs().max(dim=0).values.cpu()  # [H, W]
                heat = EncoderAttentionVisualizer.colorize(sal, target_hw)
                panels.append((0.45 * rgb_vis + 0.55 * heat).clamp(0.0, 1.0))

        return torch.cat(panels, dim=2)
