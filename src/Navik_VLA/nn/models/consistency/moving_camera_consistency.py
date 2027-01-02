"""Consistency for a camera that rides on the robot (a wrist camera, or the G1 head)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional

from Navik_VLA.losses.regularizers.residual_penalty import residual_penalty


class MovingCameraConsistency(nn.Module):
    """If the camera moves by ``T`` between now and the predicted frame, the predicted future
    depth, moved back by ``T``, must land on the depth observed now.

    1. Every pixel of the predicted depth ``D_hat(t+k)`` becomes a 3-D point (unprojection).
    2. ``T_now_from_future`` (from the predicted actions) moves the points into today's camera.
    3. Projected into today's image, their depth must equal the observed ``D(t)`` there.

    A consensus mask drops pixels whose residual is far from the median residual of the image:
    moving objects and occlusions, which no camera motion can explain. On a flat wall seen head-on
    a sideways move changes no depth, so this term cannot see it (tested).

    Pixel centres are at ``i + 0.5`` and intrinsics follow that convention (``cx = W / 2``).

    Args:
        tolerance: residuals below this many metres are free (the commanded-vs-realized gap).
        delta: Huber transition, metres.
        dynamic_threshold: pixels further than this from the median residual are dropped.
        min_valid_fraction: images with less valid overlap are skipped.
    """

    def __init__(
        self,
        tolerance: float = 0.015,
        delta: float = 0.01,
        dynamic_threshold: float = 0.03,
        min_valid_fraction: float = 0.05,
    ) -> None:
        super().__init__()
        self.tolerance, self.delta = tolerance, delta
        self.dynamic_threshold, self.min_valid_fraction = dynamic_threshold, min_valid_fraction

    def residual_map(
        self,
        depth_now: torch.Tensor,
        depth_future: torch.Tensor,
        intrinsics: torch.Tensor,
        now_from_future: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Where the two depth maps disagree after the warp.

        Returns ``(residual, keep, median)``: ``residual [B, 1, H, W]`` in metres (predicted
        depth moved into today's camera minus the depth observed there), ``keep [B, 1, H, W]``
        bool for the pixels that count (overlap, valid depth, near the consensus) and the
        per-image median residual ``[B, 1, 1, 1]``.
        """
        b, _, h, w = depth_future.shape
        dtype, device = depth_future.dtype, depth_future.device
        v, u = torch.meshgrid(
            torch.arange(h, device=device, dtype=dtype) + 0.5,
            torch.arange(w, device=device, dtype=dtype) + 0.5,
            indexing="ij",
        )
        pixels = torch.stack([u, v, torch.ones_like(u)]).reshape(1, 3, -1).expand(b, -1, -1)
        rays = torch.linalg.inv(intrinsics.to(dtype)) @ pixels  # [B, 3, HW]
        points = rays * depth_future.reshape(b, 1, -1)
        moved = now_from_future[:, :3, :3].to(dtype) @ points + now_from_future[:, :3, 3:4].to(
            dtype
        )
        z = moved[:, 2:3]
        projected = intrinsics.to(dtype) @ moved
        uv = projected[:, :2] / z.clamp(min=1e-6)
        grid = torch.stack([2 * uv[:, 0] / w - 1, 2 * uv[:, 1] / h - 1], -1).reshape(b, h, w, 2)
        observed = functional.grid_sample(
            depth_now.to(dtype), grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        z_map = z.reshape(b, 1, h, w)
        inside = (grid.abs() <= 1).all(-1).unsqueeze(1)
        valid = inside & (z_map > 0.05) & (observed > 0.05) & (depth_future > 0.05)
        residual = z_map - observed
        # Consensus: the static scene shares one residual; far from it are moving things.
        with torch.no_grad():
            flat = torch.where(valid, residual, torch.full_like(residual, float("nan"))).reshape(
                b, -1
            )
            median = torch.nanmedian(flat, dim=1).values.nan_to_num(0.0).reshape(b, 1, 1, 1)
            keep = valid & ((residual - median).abs() < self.dynamic_threshold)
        return residual, keep, median

    def forward(
        self,
        depth_now: torch.Tensor,
        depth_future: torch.Tensor,
        intrinsics: torch.Tensor,
        now_from_future: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """Compute moving-camera depth warp consistency loss per image.

        Args:
            depth_now: observed ``D(t)`` ``[B, 1, H, W]`` metres, 0 where missing.
            depth_future: predicted ``D_hat(t+k)`` ``[B, 1, H, W]`` metres.
            intrinsics: ``[B, 3, 3]``.
            now_from_future: ``[B, 4, 4]`` maps future-camera points into the current camera.

        Returns:
            ``(loss per image [B], info)``; images without enough overlap give 0.
        """
        residual, keep, median = self.residual_map(
            depth_now, depth_future, intrinsics, now_from_future
        )  # [B, 1, H, W], [B, 1, H, W], [B, 1, 1, 1]
        dtype = residual.dtype
        keep_f = keep.float()  # [B, 1, H, W]
        fraction = keep_f.mean(dim=(1, 2, 3))  # [B]
        penalty = residual_penalty(residual, self.tolerance, self.delta)  # [B, 1, H, W]
        valid_count = keep.sum(dim=(1, 2, 3)).clamp(min=1)  # [B]
        per_image = (penalty * keep).sum(dim=(1, 2, 3)) / valid_count  # [B]
        enough_overlap = (fraction > self.min_valid_fraction).to(dtype)  # [B]
        per_image = per_image * enough_overlap  # [B]
        mean_abs = (residual.abs() * keep).sum(dim=(1, 2, 3)) / valid_count  # [B]
        return per_image, {
            "valid_fraction": float(fraction.mean()),
            "median_residual_m": float(median.mean()),
            "mean_abs_residual_cm": 100 * mean_abs.detach(),  # [B]
        }
