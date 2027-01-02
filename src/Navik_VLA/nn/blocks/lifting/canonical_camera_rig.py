"""Default pinhole camera rig builder for 2D-to-3D spatial lifting."""

from __future__ import annotations

import math

import torch
from lifting.geometry import Cameras


class CanonicalCameraRig:
    """Constructs canonical robotics pinhole intrinsics and extrinsics when uncalibrated."""

    @staticmethod
    def build(
        num_cameras: int,
        image_size: tuple[int, int],
        fov_deg: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return default ``(intrinsics [N, 3, 3], cam_to_ego [N, 4, 4])`` tensors."""
        h, w = image_size
        focal = 0.5 * w / math.tan(math.radians(fov_deg) / 2.0)  # horizontal pinhole focal px
        k_single = torch.tensor(
            [[focal, 0.0, w / 2.0], [0.0, focal, h / 2.0], [0.0, 0.0, 1.0]]
        )  # [3, 3]
        intrinsics = k_single.expand(num_cameras, 3, 3).clone()  # [N, 3, 3]

        extrinsics = torch.zeros(num_cameras, 4, 4)  # [N, 4, 4]
        pitch = math.radians(15.0)  # slight downward tilt across workspace
        for idx in range(num_cameras):
            yaw = (idx - (num_cameras - 1) / 2.0) * math.radians(25.0)  # spread camera fan
            forward = torch.tensor(
                [
                    math.cos(yaw) * math.cos(pitch),
                    math.sin(yaw) * math.cos(pitch),
                    -math.sin(pitch),
                ]
            )  # [3]
            right = torch.tensor([math.sin(yaw), -math.cos(yaw), 0.0])  # [3]
            down = torch.linalg.cross(forward, right)  # [3]
            extrinsics[idx, :3, :3] = torch.stack([right, down, forward], dim=1)  # [3, 3]
            extrinsics[idx, :3, 3] = torch.tensor([0.0, 0.0, 0.35])  # [3]
            extrinsics[idx, 3, 3] = 1.0
        return intrinsics, extrinsics

    @classmethod
    def resolve(
        cls,
        *,
        batch_size: int,
        num_cameras: int,
        image_size: tuple[int, int],
        fov_deg: float,
        default_intrinsics: torch.Tensor,
        default_cam_to_ego: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
        intrinsics: torch.Tensor | None,
        cam_to_ego: torch.Tensor | None,
    ) -> Cameras:
        """Return ``Cameras`` preferring measured geometry over the canonical rig."""
        if intrinsics is None:
            k = default_intrinsics
            if k.size(0) != num_cameras:
                k, _ = cls.build(num_cameras, image_size, fov_deg)  # [N, 3, 3]
            k_out = k.unsqueeze(0).expand(batch_size, num_cameras, 3, 3).to(device=device, dtype=dtype)  # [B, N, 3, 3]
        else:
            k_out = intrinsics.to(device=device, dtype=dtype)  # [B, N, 3, 3]

        if cam_to_ego is None:
            pose = default_cam_to_ego
            if pose.size(0) != num_cameras:
                _, pose = cls.build(num_cameras, image_size, fov_deg)  # [N, 4, 4]
            pose_out = pose.unsqueeze(0).expand(batch_size, num_cameras, 4, 4).to(device=device, dtype=dtype)  # [B, N, 4, 4]
        else:
            pose_out = cam_to_ego.to(device=device, dtype=dtype)  # [B, N, 4, 4]
        return Cameras(intrinsics=k_out, cam_to_ego=pose_out, image_size=image_size)
