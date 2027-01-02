"""Scores N action trajectories paired with N depth hypotheses via SE(3) depth warping."""

from __future__ import annotations

import torch
import torch.nn as nn

from Navik_VLA.nn.blocks.heads.ego_motion_head import EgoMotionHead
from Navik_VLA.nn.blocks.kinematics import CameraRig, KinematicTree, TorchKinematics
from Navik_VLA.nn.models.consistency.moving_camera_consistency import MovingCameraConsistency


class MultiHypothesisDepthConsistency(nn.Module):
    """Evaluates depth-action geometric agreement across ``N`` candidate action trajectories
    and ``N`` predicted future depth maps (with optional predicted 6-DoF ego-motion).

    RGB and surface normals may be omitted cleanly: this scorer depends strictly on
    metric depth predictions (``[B, N, F, 1, H, W]``) and camera kinematics.
    """

    def __init__(
        self,
        tree: KinematicTree,
        rig: CameraRig,
        frame_stride: int = 5,
        tolerance: float = 0.015,
        delta: float = 0.01,
        dynamic_threshold: float = 0.03,
        temperature: float = 0.05,
    ) -> None:
        super().__init__()
        self.kinematics = TorchKinematics(tree)
        self.rig = rig
        self.frame_stride = int(frame_stride)
        self.temperature = max(float(temperature), 1e-4)
        self.moving = MovingCameraConsistency(tolerance, delta, dynamic_threshold)

    def score_trajectories(
        self,
        depth_now: torch.Tensor,
        depth_hypotheses: torch.Tensor,
        action_trajectories: torch.Tensor,
        states_now: torch.Tensor,
        ego_motion: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Score ``N`` candidate action trajectories ``[B, N, chunk, J]`` against ``N``
        predicted depth rollouts ``[B, N, F, 1, H, W]`` (or single ``[B, 1, F, 1, H, W]``).

        Returns dict with:
            - ``residuals``: ``[B, N]`` mean depth-warp error per trajectory (Huber cm^2 scale)
            - ``consistency_probs``: ``[B, N]`` softmax preference ``softmax(-residuals / T)``
            - ``best_index``: ``[B]`` index of most geometrically consistent trajectory
        """
        batch_size, n_traj, chunk, _ = action_trajectories.shape
        if depth_hypotheses.size(1) not in (1, n_traj):
            raise ValueError(
                f"Expected depth_hypotheses dim=1 to be 1 or match n_traj={n_traj} trajectories, "
                f"got {depth_hypotheses.size(1)}"
            )
        if depth_hypotheses.size(1) == 1 and n_traj > 1:
            depth_hypotheses = depth_hypotheses.expand(batch_size, n_traj, *depth_hypotheses.shape[2:])
        if ego_motion is not None and ego_motion.size(1) == 1 and n_traj > 1:
            ego_motion = ego_motion.expand(batch_size, n_traj, *ego_motion.shape[2:])
        num_frames = depth_hypotheses.size(2)
        h_steps = [f for f in range(num_frames) if (f + 1) * self.frame_stride - 1 < chunk]
        if not h_steps:
            zeros = action_trajectories.new_zeros(batch_size, n_traj)
            return {
                "residuals": zeros,
                "consistency_probs": torch.full_like(zeros, 1.0 / max(n_traj, 1)),
                "best_index": torch.zeros(batch_size, dtype=torch.long, device=action_trajectories.device),
            }

        k = torch.as_tensor(self.rig.intrinsics, dtype=torch.float32, device=action_trajectories.device).expand(
            batch_size, 3, 3
        )
        now_pose = self.kinematics.camera_poses(states_now.float(), self.rig)  # [B, 4, 4]
        inv_now = torch.linalg.inv(now_pose)

        per_traj = []
        for n in range(n_traj):
            frame_errs = []
            for f in h_steps:
                step_idx = (f + 1) * self.frame_stride - 1
                q_hat = action_trajectories[:, n, step_idx].float()
                future_pose = self.kinematics.camera_poses(q_hat, self.rig)
                rel_pose = inv_now @ future_pose
                if ego_motion is not None:
                    ego_se3 = EgoMotionHead.to_se3(ego_motion[:, n, f].float())
                    rel_pose = 0.5 * rel_pose + 0.5 * ego_se3
                err, _ = self.moving(
                    depth_now.float(),
                    depth_hypotheses[:, n, f].float(),
                    k,
                    rel_pose,
                )
                frame_errs.append(err)
            per_traj.append(torch.stack(frame_errs, dim=-1).mean(dim=-1))

        residuals = torch.stack(per_traj, dim=1)  # [B, N]
        probs = torch.softmax(-residuals / self.temperature, dim=-1)
        best = residuals.argmin(dim=-1)
        return {
            "residuals": residuals,
            "consistency_probs": probs,
            "best_index": best,
        }
