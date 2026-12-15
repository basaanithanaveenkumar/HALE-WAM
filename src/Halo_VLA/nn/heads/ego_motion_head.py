"""Predicts 6-DoF relative camera ego-motion and pose changes from world-model conditioning."""

from __future__ import annotations

import torch
import torch.nn as nn


class EgoMotionHead(nn.Module):
    """MLP predicting 6-DoF camera ego-motion ``(dx, dy, dz, rx, ry, rz)`` per future frame.

    Depth alone is ambiguous under camera motion: predicting relative ``SE(3)`` camera pose
    disambiguates static environment depth from ego-motion and pairs directly with action trajectories.

    Args:
        in_dim: conditioning width ``D`` from the world-model context block.
        hidden_dim: internal MLP width.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 6),
        )

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        """``cond [N, D]`` -> 6-DoF relative ego-motion ``[N, 6]`` ``(dx, dy, dz, wx, wy, wz)``."""
        h = cond.float()  # [N, D]
        delta_pose = self.net(h)  # [N, 6]
        return delta_pose

    @staticmethod
    def to_se3(pose_6d: torch.Tensor) -> torch.Tensor:
        """Convert ``pose_6d [..., 6]`` ``(t, w)`` into ``4x4`` homogeneous ``SE(3)`` transforms."""
        batch_shape = pose_6d.shape[:-1]
        t = pose_6d[..., :3]  # [..., 3]
        w = pose_6d[..., 3:]  # [..., 3]
        theta = torch.linalg.norm(w, dim=-1, keepdim=True).clamp(min=1e-6)  # [..., 1]
        k = w / theta  # [..., 3] unit axis
        kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
        zeros = torch.zeros_like(kx)
        K = torch.stack(
            [
                torch.stack([zeros, -kz, ky], dim=-1),
                torch.stack([kz, zeros, -kx], dim=-1),
                torch.stack([-ky, kx, zeros], dim=-1),
            ],
            dim=-2,
        )  # [..., 3, 3]
        eye = torch.eye(3, device=pose_6d.device, dtype=pose_6d.dtype).expand(*batch_shape, 3, 3)
        sin_t = torch.sin(theta).unsqueeze(-1)
        one_minus_cos = (1.0 - torch.cos(theta)).unsqueeze(-1)
        rot = eye + sin_t * K + one_minus_cos * (K @ K)  # [..., 3, 3]

        mat = torch.eye(4, device=pose_6d.device, dtype=pose_6d.dtype).expand(*batch_shape, 4, 4).clone()
        mat[..., :3, :3] = rot
        mat[..., :3, 3] = t
        return mat
