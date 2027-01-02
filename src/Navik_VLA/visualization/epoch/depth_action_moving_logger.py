"""Moving-camera depth-action consistency metrics and TensorBoard panel logging."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from Navik_VLA.nn.models.consistency.depth_action_consistency import DepthActionConsistency
from Navik_VLA.visualization.epoch.depth_figure_plotter import DepthFigurePlotter


class DepthActionMovingLogger:
    """Computes warped depth residuals for a moving camera rig and logs figures."""

    @classmethod
    def log(
        cls,
        writer: Any,
        epoch: int,
        consistency: DepthActionConsistency,
        cam_idx: int,
        rig: Any,
        usable_frames: list[int],
        actions_u: torch.Tensor,
        offsets: torch.Tensor | None,
        joint_states: torch.Tensor,
        q_now: torch.Tensor,
        gt_rgb: torch.Tensor,
        gt_depth: torch.Tensor,
        pred_depth: torch.Tensor,
        depth_now: torch.Tensor,
        *,
        max_vis_frames: int = 4,
    ) -> None:
        """Compute warped depth residuals, emit figures, and record scalar diagnostics."""
        device = gt_depth.device
        dtype = torch.float32
        k = torch.as_tensor(rig.intrinsics, dtype=dtype, device=device).unsqueeze(0)
        tol = float(consistency.moving.tolerance)
        vmin, vmax = DepthFigurePlotter.depth_bounds(gt_depth, usable_frames)

        res_pred_series, res_gt_series, valid_frac_series, mae_cm_series = [], [], [], []
        frame_data: dict[int, dict[str, np.ndarray]] = {}

        with torch.no_grad():
            now_pose = consistency.kinematics.camera_poses(q_now, rig)
            d_now_b = depth_now.unsqueeze(0).to(dtype)
            for f in usable_frames:
                step_idx = consistency.action_step(f)
                q_hat = actions_u[0:1, step_idx].to(dtype)
                if offsets is not None:
                    q_hat = q_hat - offsets[0:1, f].to(dtype)
                q_true = joint_states[0:1, f + 1].to(dtype)
                pred_pose = consistency.kinematics.camera_poses(q_hat, rig)
                true_pose = consistency.kinematics.camera_poses(q_true, rig)
                d_gt_f, d_pr_f = gt_depth[f : f + 1], pred_depth[f : f + 1]
                res_p, keep_p, _ = consistency.moving.residual_map(d_now_b, d_pr_f, k, torch.linalg.inv(now_pose) @ pred_pose)
                res_g, keep_g, _ = consistency.moving.residual_map(d_now_b, d_gt_f, k, torch.linalg.inv(now_pose) @ true_pose)
                valid_frac_series.append(float(keep_p.float().mean().item()))
                res_pred_series.append(float(100.0 * res_p.abs()[keep_p].mean().item()) if bool(keep_p.any()) else 0.0)
                res_gt_series.append(float(100.0 * res_g.abs()[keep_g].mean().item()) if bool(keep_g.any()) else 0.0)
                gt_valid_px = d_gt_f > 0.01
                mae_cm_series.append(float(100.0 * (d_pr_f - d_gt_f).abs()[gt_valid_px].mean().item()) if bool(gt_valid_px.any()) else 0.0)
                frame_data[f] = {
                    "rgb": gt_rgb[f].permute(1, 2, 0).detach().cpu().numpy(),
                    "gt_depth": d_gt_f[0, 0].detach().cpu().numpy(),
                    "pred_depth": d_pr_f[0, 0].detach().cpu().numpy(),
                    "res_abs": res_p[0, 0].abs().detach().cpu().numpy(),
                    "keep": keep_p[0, 0].detach().cpu().numpy(),
                }

        DepthFigurePlotter.emit_moving_panels(
            writer, epoch, consistency, cam_idx, rig, usable_frames, frame_data,
            vmin=vmin, vmax=vmax, tol=tol,
            res_pred_series=res_pred_series, res_gt_series=res_gt_series,
            mae_cm_series=mae_cm_series, max_vis_frames=max_vis_frames,
        )
        writer.add_scalar(f"depth_action_debug/{rig.name}/mean_abs_residual_cm", float(np.mean(res_pred_series)), epoch)
        writer.add_scalar(f"depth_action_debug/{rig.name}/gt_sanity_residual_cm", float(np.mean(res_gt_series)), epoch)
        writer.add_scalar(f"depth_action_debug/{rig.name}/pred_depth_mae_cm", float(np.mean(mae_cm_series)), epoch)
        writer.add_scalar(f"depth_action_debug/{rig.name}/valid_fraction", float(np.mean(valid_frac_series)), epoch)
