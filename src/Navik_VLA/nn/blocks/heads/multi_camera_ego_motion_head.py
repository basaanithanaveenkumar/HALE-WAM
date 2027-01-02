"""Predicts 6-DoF relative camera ego-motion for all input camera variants."""

from __future__ import annotations

import torch
import torch.nn as nn

from Navik_VLA.nn.blocks.heads.ego_motion_head import EgoMotionHead


class MultiCameraEgoMotionHead(nn.Module):
    """Shared MLP with learned camera embeddings predicting 6-DoF ego-motion per camera variant.

    Distinguishes camera variants (e.g. static overhead, moving left wrist, moving right wrist)
    via ``camera_embeddings`` while sharing the twist regression MLP across cameras.
    """

    def __init__(self, in_dim: int, num_cameras: int = 3, hidden_dim: int = 256) -> None:
        super().__init__()
        if num_cameras < 1:
            raise ValueError(f"num_cameras must be >= 1, got {num_cameras}")
        self.num_cameras = num_cameras
        self.camera_embeddings = nn.Embedding(num_cameras, in_dim)
        self.norm = nn.LayerNorm(in_dim)
        self.input_projection = nn.Linear(in_dim, hidden_dim)
        self.activation_1 = nn.SiLU()
        self.hidden_projection = nn.Linear(hidden_dim, hidden_dim // 2)
        self.activation_2 = nn.SiLU()
        self.output_projection = nn.Linear(hidden_dim // 2, 6)

    def forward(
        self,
        cond: torch.Tensor,
        camera_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict 6-DoF twists ``[N, C, 6]`` from conditioning ``cond [N, D]``."""
        # Step 1: select camera embeddings for requested variants (default: all cameras 0..C-1).
        if camera_ids is None:
            cam_idx = torch.arange(self.num_cameras, device=cond.device)  # [C]
        else:
            cam_idx = camera_ids.to(device=cond.device, dtype=torch.long)  # [C]
        cam_emb = self.camera_embeddings(cam_idx).float()  # [C, D]

        # Step 2: broadcast-add camera identity embeddings onto per-frame conditioning.
        cond_float = cond.float().unsqueeze(1)  # [N, 1, D]
        camera_cond = cond_float + cam_emb.unsqueeze(0)  # [N, C, D]

        # Step 3: normalize and regress 6-DoF twist (dx, dy, dz, wx, wy, wz) per camera.
        hidden = self.norm(camera_cond)  # [N, C, D]
        hidden = self.input_projection(hidden)  # [N, C, D] -> [N, C, hidden_dim]
        hidden = self.activation_1(hidden)  # [N, C, hidden_dim]
        hidden = self.hidden_projection(hidden)  # [N, C, hidden_dim] -> [N, C, hidden_dim // 2]
        hidden = self.activation_2(hidden)  # [N, C, hidden_dim // 2]
        return self.output_projection(hidden)  # [N, C, hidden_dim // 2] -> [N, C, 6]

    @staticmethod
    def to_se3(pose_6d: torch.Tensor) -> torch.Tensor:
        """Convert ``pose_6d [..., 6]`` into ``4x4`` homogeneous ``SE(3)`` transforms."""
        return EgoMotionHead.to_se3(pose_6d)
