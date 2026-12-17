"""Lightweight per-epoch TensorBoard panel of input RGB and TPV tri-plane feature maps."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from Halo_VLA.models.vision_encoders import encode_spatial_features

# 5-stop Viridis-inspired RGB colormap [5, 3] in [0, 1] for fast pure-PyTorch rendering.
_CMAP_STOPS = torch.tensor(
    [
        [0.267, 0.005, 0.329],
        [0.230, 0.322, 0.546],
        [0.128, 0.567, 0.551],
        [0.369, 0.789, 0.383],
        [0.993, 0.906, 0.144],
    ],
    dtype=torch.float32,
)


def _colorize_heatmap(energy: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """Convert a 2D ``[H, W]`` feature-energy map to ``[3, target_H, target_W]`` RGB in ``[0, 1]``."""
    low = energy.min()
    span = (energy.max() - low).clamp(min=1e-6)
    normed = ((energy - low) / span).clamp(0.0, 1.0)
    resized = F.interpolate(
        normed.unsqueeze(0).unsqueeze(0), size=target_hw, mode="bilinear", align_corners=False
    )[0, 0]
    stops = _CMAP_STOPS.to(resized.device)
    scaled = resized * (stops.size(0) - 1)
    idx_low = scaled.long().clamp(max=stops.size(0) - 2)
    frac = (scaled - idx_low.float()).unsqueeze(-1)
    rgb = stops[idx_low] * (1.0 - frac) + stops[idx_low + 1] * frac
    return rgb.permute(2, 0, 1).contiguous()


@torch.no_grad()
def build_tpv_epoch_panel(model: torch.nn.Module, batch: dict | None) -> torch.Tensor | None:
    """Render ``[Input RGB | TPV XY | TPV XZ | TPV YZ]`` ``[3, H, 4*W]`` on CPU, or ``None``."""
    if batch is None or "images" not in batch:
        return None
    lifter = getattr(model, "spatial_lifter", None)
    vision = getattr(model, "vit_vision_encoder", None)
    if lifter is None or vision is None:
        return None

    images = batch["images"]
    if images.dim() == 5:
        frame_idx = -1
        if "image_mask" in batch and batch["image_mask"] is not None:
            valid_count = int(batch["image_mask"][0].sum().item())
            if valid_count > 0:
                frame_idx = valid_count - 1
        img = images[:1, frame_idx]
    else:
        img = images[:1]

    intrinsics = None
    cam_to_ego = None
    if "intrinsics" in batch and "cam_to_ego" in batch:
        intrinsics = batch["intrinsics"][:1, :1]
        cam_to_ego = batch["cam_to_ego"][:1, :1]

    was_training = model.training
    model.eval()
    try:
        spatial = encode_spatial_features(vision, img)
        lift_out = lifter(
            spatial.unsqueeze(1), intrinsics=intrinsics, cam_to_ego=cam_to_ego
        )
    finally:
        if was_training:
            model.train()

    if not lift_out.planes:
        return None

    rgb_vis = img[0].detach().float().cpu()
    rgb_vis = (rgb_vis - rgb_vis.min()) / (rgb_vis.max() - rgb_vis.min() + 1e-6)
    target_hw = (rgb_vis.size(1), rgb_vis.size(2))

    panels = [rgb_vis]
    for plane_name in ("xy", "xz", "yz"):
        plane = lift_out.planes.get(plane_name)
        if plane is None:
            panels.append(torch.zeros_like(rgb_vis))
            continue
        energy = plane[0].detach().float().cpu().norm(dim=0)
        panels.append(_colorize_heatmap(energy, target_hw))

    return torch.cat(panels, dim=2)
