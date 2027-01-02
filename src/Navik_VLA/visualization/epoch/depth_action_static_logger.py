"""Static-camera depth-action consistency metrics and TensorBoard panel logging."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from Navik_VLA.nn.models.consistency.depth_action_consistency import DepthActionConsistency
from Navik_VLA.nn.models.consistency.static_camera_consistency import StaticCameraConsistency
from Navik_VLA.visualization.epoch.depth_figure_plotter import DepthFigurePlotter


class DepthActionStaticLogger:
    """Computes projected robot surface residuals for a static camera rig and logs figures."""

    @classmethod
    def log(
        cls,
        writer: Any,
        epoch: int,
        consistency: DepthActionConsistency,
        rig: Any,
        usable_frames: list[int],
        actions_u: torch.Tensor,
        offsets: torch.Tensor | None,
        joint_states: torch.Tensor,
        q_now: torch.Tensor,
        gt_rgb: torch.Tensor,
        gt_depth: torch.Tensor,
        pred_depth: torch.Tensor,
        *,
        max_vis_frames: int = 4,
    ) -> None:
        """Compute static-camera residuals, emit figures/video, and record scalar diagnostics."""
        device = gt_depth.device
        dtype = torch.float32
        h, w = int(gt_depth.shape[-2]), int(gt_depth.shape[-1])
        k = torch.as_tensor(rig.intrinsics, dtype=dtype, device=device).unsqueeze(0)  # [1, 3, 3]
        tol = float(consistency.static.tolerance)
        dyn_thr = float(consistency.static.dynamic_threshold)
        vmin, vmax = DepthFigurePlotter.depth_bounds(gt_depth, usable_frames)

        z_fk_series, d_pred_series, d_true_series = [], [], []
        res_pred_series, res_gt_series, vis_counts, mae_cm_series = [], [], [], []
        frame_data: dict[int, dict[str, np.ndarray]] = {}

        with torch.no_grad():
            pts_now = consistency.kinematics.surface_points(q_now)
            for f in usable_frames:
                step_idx = consistency.action_step(f)
                q_hat = actions_u[0:1, step_idx].to(dtype)
                if offsets is not None:
                    q_hat = q_hat - offsets[0:1, f].to(dtype)
                q_true = joint_states[0:1, f + 1].to(dtype)
                pose = consistency.kinematics.camera_poses(q_hat, rig)
                pts_pred = consistency.kinematics.surface_points(q_hat)
                pts_true = consistency.kinematics.surface_points(q_true)
                uv_now, _ = StaticCameraConsistency.project(pts_now, pose, k)
                uv_true, z_true = StaticCameraConsistency.project(pts_true, pose, k)
                uv_pred, z_pred = StaticCameraConsistency.project(pts_pred, pose, k)

                inside = (uv_true[..., 0] >= 0) & (uv_true[..., 0] < w) & (uv_true[..., 1] >= 0) & (uv_true[..., 1] < h)
                d_gt_f, d_pr_f = gt_depth[f : f + 1], pred_depth[f : f + 1]
                seen_gt = StaticCameraConsistency.sample(d_gt_f, uv_true)
                seen_pr = StaticCameraConsistency.sample(d_pr_f, uv_pred)
                visible = inside & (z_true > 0.05) & ((z_true - seen_gt).abs() < consistency.static.visibility_tolerance)
                res_pred, res_gt = z_pred - seen_pr, z_true - seen_gt
                vis_mask = visible[0]

                if bool(vis_mask.any()):
                    z_fk_series.append(float(z_pred[0, vis_mask].mean().item()))
                    d_pred_series.append(float(seen_pr[0, vis_mask].mean().item()))
                    d_true_series.append(float(seen_gt[0, vis_mask].mean().item()))
                    res_pred_series.append(float(100.0 * res_pred[0, vis_mask].abs().mean().item()))
                    res_gt_series.append(float(100.0 * res_gt[0, vis_mask].abs().mean().item()))
                    vis_counts.append(float(vis_mask.sum().item()))
                else:
                    z_fk_series.append(0.0)
                    d_pred_series.append(0.0)
                    d_true_series.append(0.0)
                    res_pred_series.append(0.0)
                    res_gt_series.append(0.0)
                    vis_counts.append(0.0)
                gt_valid_px = d_gt_f > 0.01
                mae_cm_series.append(float(100.0 * (d_pr_f - d_gt_f).abs()[gt_valid_px].mean().item()) if bool(gt_valid_px.any()) else 0.0)
                frame_data[f] = {
                    "rgb": gt_rgb[f].permute(1, 2, 0).detach().cpu().numpy(),
                    "gt_depth": d_gt_f[0, 0].detach().cpu().numpy(),
                    "pred_depth": d_pr_f[0, 0].detach().cpu().numpy(),
                    "uv_now": uv_now[0].detach().cpu().numpy(),
                    "uv_true": uv_true[0].detach().cpu().numpy(),
                    "uv_pred": uv_pred[0].detach().cpu().numpy(),
                    "vis": vis_mask.detach().cpu().numpy(),
                    "res_abs": res_pred[0].abs().detach().cpu().numpy(),
                }

        DepthFigurePlotter.emit_static_panels(
            writer, epoch, consistency, rig, usable_frames, frame_data,
            h=h, w=w, vmin=vmin, vmax=vmax, tol=tol, dyn_thr=dyn_thr,
            z_fk_series=z_fk_series, d_pred_series=d_pred_series, d_true_series=d_true_series,
            res_pred_series=res_pred_series, res_gt_series=res_gt_series,
            mae_cm_series=mae_cm_series, max_vis_frames=max_vis_frames,
        )
        writer.add_scalar(f"depth_action_debug/{rig.name}/mean_abs_residual_cm", float(np.mean(res_pred_series)), epoch)
        writer.add_scalar(f"depth_action_debug/{rig.name}/gt_sanity_residual_cm", float(np.mean(res_gt_series)), epoch)
        writer.add_scalar(f"depth_action_debug/{rig.name}/pred_depth_mae_cm", float(np.mean(mae_cm_series)), epoch)
        writer.add_scalar(f"depth_action_debug/{rig.name}/visible_points", float(np.mean(vis_counts)), epoch)
