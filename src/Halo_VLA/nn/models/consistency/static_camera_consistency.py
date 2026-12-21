"""Consistency for a camera fixed in the world (overhead, operator view, G1 world camera)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional

from Halo_VLA.losses.regularizers.residual_penalty import residual_penalty


class StaticCameraConsistency(nn.Module):
    """A fixed camera does not move, so the image as a whole says nothing about the action. The
    arm does: placing its surface points with the predicted joint positions (forward kinematics)
    and projecting them into the camera, the predicted depth at those pixels must equal the
    points' distance. Only points the camera can see count: a point is visible when, placed with
    the true future joint positions, its depth matches the true future depth there.

    A point near the arm's outline that shifts a few millimetres sideways lands on the floor
    behind it, a residual of tens of centimetres that no small arm motion explains. As in
    :class:`MovingCameraConsistency`, points further than ``dynamic_threshold`` from the image's
    median residual are dropped.

    Args:
        tolerance, delta: as in :class:`MovingCameraConsistency` (metres).
        visibility_tolerance: a point is visible when within this many metres of the true depth.
        dynamic_threshold: points further than this from the median residual are dropped.
    """

    def __init__(
        self,
        tolerance: float = 0.015,
        delta: float = 0.01,
        visibility_tolerance: float = 0.02,
        dynamic_threshold: float = 0.03,
    ) -> None:
        super().__init__()
        self.tolerance, self.delta, self.visibility_tolerance = (
            tolerance,
            delta,
            visibility_tolerance,
        )
        self.dynamic_threshold = dynamic_threshold

    @staticmethod
    def project(
        points_world: torch.Tensor, world_from_camera: torch.Tensor, intrinsics: torch.Tensor
    ):
        """``[B, P, 3]`` world points -> pixel ``uv [B, P, 2]`` and depth ``z [B, P]``."""
        camera_from_world = torch.linalg.inv(world_from_camera)
        local = (camera_from_world[:, None, :3, :3] @ points_world[..., None])[
            ..., 0
        ] + camera_from_world[:, None, :3, 3]
        z = local[..., 2]
        pixel = (intrinsics[:, None] @ local[..., None])[..., 0]
        return pixel[..., :2] / z[..., None].clamp(min=1e-6), z

    @staticmethod
    def sample(depth: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
        """Bilinear depth ``[B, 1, H, W]`` at pixel coordinates ``uv [B, P, 2]`` -> ``[B, P]``."""
        h, w = depth.shape[-2:]
        grid = torch.stack([2 * uv[..., 0] / w - 1, 2 * uv[..., 1] / h - 1], -1)[
            :, None
        ]  # [B, 1, P, 2]
        return functional.grid_sample(
            depth, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )[:, 0, 0]

    def forward(
        self,
        depth_future: torch.Tensor,
        points_predicted: torch.Tensor,
        points_true: torch.Tensor,
        depth_true: torch.Tensor,
        world_from_camera: torch.Tensor,
        intrinsics: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """
        Args:
            depth_future: predicted ``D_hat(t+k)`` ``[B, 1, H, W]`` metres.
            points_predicted: arm points placed with the predicted joint positions ``[B, P, 3]``.
            points_true: the same points placed with the true future joint positions.
            depth_true: the true ``D(t+k)`` ``[B, 1, H, W]``, for visibility only.
            world_from_camera, intrinsics: ``[B, 4, 4]`` and ``[B, 3, 3]``.

        Returns:
            ``(loss per image [B], info)``.
        """
        h, w = depth_future.shape[-2:]
        dtype = depth_future.dtype
        world_from_camera, intrinsics = world_from_camera.to(dtype), intrinsics.to(dtype)
        with torch.no_grad():  # which points the camera sees, decided by the truth
            uv_true, z_true = self.project(points_true.to(dtype), world_from_camera, intrinsics)
            inside = (
                (uv_true[..., 0] >= 0)
                & (uv_true[..., 0] < w)
                & (uv_true[..., 1] >= 0)
                & (uv_true[..., 1] < h)
            )
            seen = self.sample(depth_true.to(dtype), uv_true)
            visible = inside & (z_true > 0.05) & ((z_true - seen).abs() < self.visibility_tolerance)
        uv, z = self.project(points_predicted.to(dtype), world_from_camera, intrinsics)
        residual = z - self.sample(depth_future, uv)
        with torch.no_grad():  # consensus: drop points that fell off the arm's outline
            flat = torch.where(visible, residual, torch.full_like(residual, float("nan")))
            median = torch.nanmedian(flat, dim=1).values.nan_to_num(0.0)[:, None]
            visible = visible & ((residual - median).abs() < self.dynamic_threshold)
        penalty = residual_penalty(residual, self.tolerance, self.delta)
        per_image = (penalty * visible).sum(1) / visible.sum(1).clamp(min=1)
        mean_abs = (residual.abs() * visible).sum(1) / visible.sum(1).clamp(min=1)
        return per_image, {
            "visible_points": float(visible.float().sum(1).mean()),
            "mean_abs_residual_cm": 100 * mean_abs.detach(),
        }
