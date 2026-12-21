"""TensorBoard visual diagnostics for debugging depth-action consistency after every epoch."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from torch import nn  # noqa: E402

from Halo_VLA.data.generation.geometry_encoding import decode_depth  # noqa: E402
from Halo_VLA.nn.models.consistency.depth_action_consistency import DepthActionConsistency  # noqa: E402
from Halo_VLA.nn.models.consistency.static_camera_consistency import StaticCameraConsistency  # noqa: E402


def _figure_to_chw(fig: plt.Figure) -> torch.Tensor:
    """Render a matplotlib figure to a float32 ``[3, H, W]`` tensor in ``[0, 1]``."""
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.float32) / 255.0
    rgb = rgba[..., :3].copy()
    plt.close(fig)
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous()


def _colorize_depth(
    depth_m: np.ndarray,
    vmin: float,
    vmax: float,
    cmap_name: str = "inferno",
) -> np.ndarray:
    """Normalize a 2-D depth map (metres) to ``[0, 1]`` and apply a matplotlib colormap."""
    denom = max(vmax - vmin, 1e-5)
    normed = np.clip((depth_m - vmin) / denom, 0.0, 1.0)
    cmap = matplotlib.colormaps[cmap_name]
    rgb = cmap(normed)[..., :3].astype(np.float32)
    invalid = ~np.isfinite(depth_m) | (depth_m <= 0.0)
    rgb[invalid] = 0.0
    return rgb


def _pick_vis_frames(usable_frames: list[int], max_frames: int = 4) -> list[int]:
    """Select up to ``max_frames`` evenly spaced frame indices."""
    if len(usable_frames) <= max_frames:
        return list(usable_frames)
    idxs = np.linspace(0, len(usable_frames) - 1, max_frames, dtype=int)
    return [usable_frames[int(i)] for i in idxs]


class DepthActionTensorBoardLogger:
    """Logs depth maps, projected robot movement, overlays, and residual curves to TensorBoard."""

    MAX_VIS_FRAMES = 4

    def log_epoch(
        self,
        writer: Any,
        epoch: int,
        model: nn.Module,
        consistency: DepthActionConsistency,
        batch: dict[str, Any] | None,
        *,
        device: torch.device | None = None,
        amp_dtype: torch.dtype | None = None,
    ) -> None:
        """Run a lightweight eval pass on sample 0 and emit depth-action debug figures and scalars."""
        if writer is None or model is None or consistency is None or batch is None:
            return
        if "joint_states" not in batch or "future_geometry" not in batch or "future_valid" not in batch:
            return

        vp = getattr(model, "meanflow_visual_predictor", None)
        if vp is None or not getattr(getattr(vp, "targets", None), "has_depth", False):
            return

        target_device = device if device is not None else next(model.parameters()).device
        was_training = model.training
        model.eval()
        try:
            b_images = batch["images"][:1].to(target_device)
            b_ids = batch["input_ids"][:1].to(target_device)
            b_attn = batch["attention_mask"][:1].to(target_device)
            b_states = batch["states"][:1].to(target_device)
            b_img_mask = batch["image_mask"][:1].to(target_device) if "image_mask" in batch else None
            calibration = None
            if "intrinsics" in batch and "cam_to_ego" in batch:
                calibration = {
                    "intrinsics": batch["intrinsics"][:1].to(target_device),
                    "cam_to_ego": batch["cam_to_ego"][:1].to(target_device),
                }

            autocast_ctx = (
                torch.autocast(device_type=target_device.type, dtype=amp_dtype)
                if amp_dtype is not None and target_device.type in ("cuda", "mps")
                else nullcontext()
            )
            with torch.no_grad(), autocast_ctx:
                _, action_hiddens, visual_context_emb, wv_queries = model(
                    images=b_images,
                    input_ids=b_ids,
                    attention_mask=b_attn,
                    states=b_states,
                    image_mask=b_img_mask,
                    calibration=calibration,
                )
                pred_actions = (
                    model.sample_actions(action_hiddens)
                    if action_hiddens is not None
                    else batch["actions"][:1].to(target_device)
                )
                if pred_actions is None:
                    pred_actions = batch["actions"][:1].to(target_device)
                if pred_actions.ndim == 4:
                    pred_actions = pred_actions[:, 0]
                expected_dim = int(batch["joint_states"].size(-1))
                if pred_actions.size(-1) > expected_dim:
                    from Halo_VLA.data.datasets.embodiment_slots import EmbodimentSlots

                    if pred_actions.size(-1) >= EmbodimentSlots.UNIFIED_DIM and expected_dim == 14:
                        start, stop = EmbodimentSlots.slice_for("aloha", int(pred_actions.size(-1)))
                        pred_actions = pred_actions[..., start:stop]
                    else:
                        pred_actions = pred_actions[..., :expected_dim]

                ctx_emb = (
                    visual_context_emb
                    if visual_context_emb is not None
                    else (wv_queries if wv_queries is not None else action_hiddens)
                )
                if ctx_emb is None:
                    return
                total_frames = int(batch["future_geometry"].size(1))
                height, width = int(batch["future_geometry"].shape[-2]), int(batch["future_geometry"].shape[-1])
                from Halo_VLA.nn.models.visual_prediction.observed_frame import last_observed_frame

                present_frame = last_observed_frame(b_images, b_img_mask)
                pred_raw = vp.predict_future_frames(
                    height,
                    width,
                    ctx_emb,
                    num_frames=total_frames,
                    world_video_query_hiddens=wv_queries,
                    present_frame=present_frame,
                )

            num_cams = len(consistency.rigs)
            per_cam = total_frames // max(num_cams, 1)
            if per_cam <= 0:
                return

            depth_slice = vp.targets.slice("depth")
            pred_depth_all = (
                decode_depth(pred_raw[0, :, depth_slice].float())
                .view(num_cams, per_cam, 1, height, width)
                .to(target_device)
            )
            gt_geom = batch["future_geometry"][:1].to(target_device).float()
            gt_valid = batch["future_valid"][:1].to(target_device).float()
            gt_depth_all = (
                (decode_depth(gt_geom[:, :, :1]) * gt_valid)
                .view(num_cams, per_cam, 1, height, width)
            )

            if "future_frames" in batch:
                mean = torch.tensor(model.config.img_mean, device=target_device, dtype=torch.float32).view(1, 3, 1, 1)
                std = torch.tensor(model.config.img_std, device=target_device, dtype=torch.float32).view(1, 3, 1, 1)
                ff = batch["future_frames"][:1].to(target_device).float()[0]
                gt_rgb_all = (ff * std + mean).clamp(0.0, 1.0).view(num_cams, per_cam, 3, height, width)
            else:
                gt_rgb_all = torch.zeros(num_cams, per_cam, 3, height, width, device=target_device)

            joint_states = batch["joint_states"][:1].to(target_device).float()
            offsets = batch["joint_offsets"][:1].to(target_device).float() if "joint_offsets" in batch else None
            depth_now_all = batch["depth_now"][:1].to(target_device).float() if "depth_now" in batch else None

            actions_u = pred_actions[:1].float().to(target_device) * consistency.action_std.float() + consistency.action_mean.float()
            if consistency.action_mode == "delta":
                actions_u = joint_states[:, :1, :] + torch.cumsum(actions_u * consistency.action_scale.float(), dim=1)

            usable_frames = [f for f in range(per_cam) if consistency.action_step(f) < consistency.chunk_size]
            if not usable_frames:
                return

            q_now = joint_states[0:1, 0]  # [1, J]
            for c, rig in enumerate(consistency.rigs):
                if rig.mount == "moving" and depth_now_all is not None:
                    self._log_moving_camera(
                        writer,
                        epoch,
                        consistency,
                        c,
                        rig,
                        usable_frames,
                        actions_u,
                        offsets,
                        joint_states,
                        q_now,
                        gt_rgb_all[c],
                        gt_depth_all[c],
                        pred_depth_all[c],
                        depth_now_all[0, c],
                    )
                else:
                    self._log_static_camera(
                        writer,
                        epoch,
                        consistency,
                        rig,
                        usable_frames,
                        actions_u,
                        offsets,
                        joint_states,
                        q_now,
                        gt_rgb_all[c],
                        gt_depth_all[c],
                        pred_depth_all[c],
                    )

            writer.add_scalar("depth_action_debug/consistency_weight", float(consistency.scale()), epoch)
            writer.add_scalar("depth_action_debug/consistency_steps", float(int(consistency.steps)), epoch)
        finally:
            if was_training:
                model.train()

    def _log_static_camera(
        self,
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
    ) -> None:
        device = gt_depth.device
        dtype = torch.float32
        h, w = int(gt_depth.shape[-2]), int(gt_depth.shape[-1])
        k = torch.as_tensor(rig.intrinsics, dtype=dtype, device=device).unsqueeze(0)  # [1, 3, 3]
        tol = float(consistency.static.tolerance)
        dyn_thr = float(consistency.static.dynamic_threshold)

        # Shared depth color range across all usable frames.
        valid_gt = gt_depth[usable_frames]
        valid_vals = valid_gt[valid_gt > 0.01]
        if valid_vals.numel() > 0:
            vmin = float(torch.quantile(valid_vals, 0.02).item())
            vmax = float(torch.quantile(valid_vals, 0.98).item())
        else:
            vmin, vmax = 0.0, 2.0
        if vmax - vmin < 0.05:
            vmax = vmin + 0.5

        z_fk_series: list[float] = []
        d_pred_series: list[float] = []
        d_true_series: list[float] = []
        res_pred_series: list[float] = []
        res_gt_series: list[float] = []
        vis_counts: list[float] = []
        mae_cm_series: list[float] = []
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

                inside = (
                    (uv_true[..., 0] >= 0)
                    & (uv_true[..., 0] < w)
                    & (uv_true[..., 1] >= 0)
                    & (uv_true[..., 1] < h)
                )
                d_gt_f = gt_depth[f : f + 1]
                d_pr_f = pred_depth[f : f + 1]
                seen_gt = StaticCameraConsistency.sample(d_gt_f, uv_true)
                seen_pr = StaticCameraConsistency.sample(d_pr_f, uv_pred)
                visible = inside & (z_true > 0.05) & ((z_true - seen_gt).abs() < consistency.static.visibility_tolerance)

                res_pred = z_pred - seen_pr
                res_gt = z_true - seen_gt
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
                if bool(gt_valid_px.any()):
                    mae_cm_series.append(float(100.0 * (d_pr_f - d_gt_f).abs()[gt_valid_px].mean().item()))
                else:
                    mae_cm_series.append(0.0)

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

        vis_frames = _pick_vis_frames(usable_frames, self.MAX_VIS_FRAMES)
        ncols = len(vis_frames)

        # Panel 1: 4 rows x ncols — RGB+movement, GT depth, Pred depth, Pred depth+robot overlay.
        fig1, axes1 = plt.subplots(4, ncols, figsize=(3.2 * ncols, 11.2), squeeze=False)
        row_titles = [
            "RGB + Robot Movement\n(lime=GT, mag=Pred, line=move)",
            f"GT Depth [{vmin:.2f}, {vmax:.2f}m]",
            f"Pred Depth [{vmin:.2f}, {vmax:.2f}m]",
            f"Pred Depth + Robot Overlay\n(g<{tol*100:.1f} y<{dyn_thr*100:.1f} r>={dyn_thr*100:.1f}cm)",
        ]
        for col, f in enumerate(vis_frames):
            fd = frame_data[f]
            gt_col = _colorize_depth(fd["gt_depth"], vmin, vmax)
            pr_col = _colorize_depth(fd["pred_depth"], vmin, vmax)
            vis = fd["vis"]
            uv_n, uv_t, uv_p = fd["uv_now"][vis], fd["uv_true"][vis], fd["uv_pred"][vis]
            res_abs = fd["res_abs"][vis]

            # Row 0: RGB + projected GT/Pred points + displacement lines (now -> pred)
            ax = axes1[0, col]
            ax.imshow(fd["rgb"])
            if len(uv_p) > 0:
                segs = np.stack([uv_n, uv_p], axis=1)
                ax.add_collection(LineCollection(segs, colors="cyan", linewidths=0.7, alpha=0.6))
                ax.scatter(uv_t[:, 0], uv_t[:, 1], s=7, c="lime", alpha=0.85, linewidths=0)
                ax.scatter(uv_p[:, 0], uv_p[:, 1], s=7, c="magenta", alpha=0.85, linewidths=0)
            ax.set_title(f"f={f} (step {consistency.action_step(f)})", fontsize=9)

            # Row 1: GT depth
            axes1[1, col].imshow(gt_col)
            # Row 2: Pred depth
            axes1[2, col].imshow(pr_col)
            # Row 3: Pred depth + robot overlay color-coded by |residual|
            ax3 = axes1[3, col]
            ax3.imshow(pr_col)
            if len(uv_p) > 0:
                colors = np.where(
                    res_abs[:, None] < tol,
                    np.array([[0.0, 1.0, 0.2]]),
                    np.where(
                        res_abs[:, None] < dyn_thr,
                        np.array([[1.0, 0.9, 0.0]]),
                        np.array([[1.0, 0.15, 0.15]]),
                    ),
                )
                ax3.scatter(uv_p[:, 0], uv_p[:, 1], s=9, c=colors, alpha=0.95, linewidths=0)

            for r in range(4):
                axes1[r, col].set_xlim(0, w)
                axes1[r, col].set_ylim(h, 0)
                axes1[r, col].set_xticks([])
                axes1[r, col].set_yticks([])
                if col == 0:
                    axes1[r, col].set_ylabel(row_titles[r], fontsize=8)
        fig1.suptitle(f"Depth-Action Consistency | {rig.name} | Epoch {epoch}", fontsize=11)
        fig1.tight_layout(rect=(0, 0, 1, 0.96))
        writer.add_image(f"depth_action/{rig.name}/rgb_depth_and_robot_overlay", _figure_to_chw(fig1), epoch, dataformats="CHW")

        # Multi-frame video: [RGB | GT depth (inferno) | Pred depth (inferno) | Pred depth + robot overlay].
        video_frames: list[np.ndarray] = []
        for f in usable_frames:
            fd = frame_data[f]
            gt_col = _colorize_depth(fd["gt_depth"], vmin, vmax)
            pr_col = _colorize_depth(fd["pred_depth"], vmin, vmax)
            panel = np.concatenate([fd["rgb"], gt_col, pr_col], axis=1)  # [H, 3W, 3]
            video_frames.append(np.clip(panel, 0.0, 1.0))
        if hasattr(writer, "add_video") and video_frames:
            vid = torch.from_numpy(np.stack(video_frames, axis=0)).permute(0, 3, 1, 2).unsqueeze(0).float()  # [1, T, 3, H, 3W]
            writer.add_video(f"depth_action/{rig.name}/overlay_video", vid, epoch, fps=2)

        # Panel 2: Depth error |D_pred - D_true| with robot movement overlay.
        fig2, axes2 = plt.subplots(1, ncols, figsize=(3.2 * ncols, 3.3), squeeze=False)
        for col, f in enumerate(vis_frames):
            fd = frame_data[f]
            err = np.abs(fd["pred_depth"] - fd["gt_depth"])
            err_col = _colorize_depth(err, 0.0, 0.25, cmap_name="magma")
            ax = axes2[0, col]
            ax.imshow(err_col)
            vis = fd["vis"]
            if np.any(vis):
                uv_p = fd["uv_pred"][vis]
                ax.scatter(uv_p[:, 0], uv_p[:, 1], s=8, c="cyan", alpha=0.9, linewidths=0)
            ax.set_xlim(0, w)
            ax.set_ylim(h, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"f={f} |MAE={mae_cm_series[usable_frames.index(f)]:.1f}cm", fontsize=9)
        fig2.suptitle(f"|D_pred - D_true| [0, 25cm] + Pred Robot Points | {rig.name} | Epoch {epoch}", fontsize=10)
        fig2.tight_layout(rect=(0, 0, 1, 0.92))
        writer.add_image(f"depth_action/{rig.name}/depth_error_with_robot", _figure_to_chw(fig2), epoch, dataformats="CHW")

        # Panel 3: Robot movement vs depth metrics curves.
        fig3, (ax_z, ax_r) = plt.subplots(1, 2, figsize=(9.2, 3.6))
        ax_z.plot(usable_frames, z_fk_series, marker="o", label="FK robot z (q_hat)")
        ax_z.plot(usable_frames, d_pred_series, marker="s", label="D_pred(uv_hat)")
        ax_z.plot(usable_frames, d_true_series, marker="^", linestyle="--", label="D_true(uv_true)")
        ax_z.set_title("Mean Robot Depth vs Depth Map (m)", fontsize=10)
        ax_z.set_xlabel("Future Frame Index")
        ax_z.set_ylabel("Depth (m)")
        ax_z.grid(True, alpha=0.3)
        ax_z.legend(fontsize=8)

        ax_r.plot(usable_frames, res_pred_series, marker="o", label="Pred action vs Pred depth")
        ax_r.plot(usable_frames, res_gt_series, marker="^", linestyle="--", label="GT action vs GT depth (sanity)")
        ax_r.axhline(tol * 100.0, color="green", linestyle=":", label=f"tolerance ({tol*100:.1f}cm)")
        ax_r.set_title("Mean |Residual| (cm)", fontsize=10)
        ax_r.set_xlabel("Future Frame Index")
        ax_r.set_ylabel("Residual (cm)")
        ax_r.grid(True, alpha=0.3)
        ax_r.legend(fontsize=8)

        fig3.suptitle(f"Robot Movement vs Depth Curves | {rig.name} | Epoch {epoch}", fontsize=11)
        fig3.tight_layout(rect=(0, 0, 1, 0.93))
        writer.add_image(f"depth_action/{rig.name}/robot_vs_depth_metrics", _figure_to_chw(fig3), epoch, dataformats="CHW")

        writer.add_scalar(f"depth_action_debug/{rig.name}/mean_abs_residual_cm", float(np.mean(res_pred_series)), epoch)
        writer.add_scalar(f"depth_action_debug/{rig.name}/gt_sanity_residual_cm", float(np.mean(res_gt_series)), epoch)
        writer.add_scalar(f"depth_action_debug/{rig.name}/pred_depth_mae_cm", float(np.mean(mae_cm_series)), epoch)
        writer.add_scalar(f"depth_action_debug/{rig.name}/visible_points", float(np.mean(vis_counts)), epoch)

    def _log_moving_camera(
        self,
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
    ) -> None:
        device = gt_depth.device
        dtype = torch.float32
        k = torch.as_tensor(rig.intrinsics, dtype=dtype, device=device).unsqueeze(0)
        tol = float(consistency.moving.tolerance)

        valid_gt = gt_depth[usable_frames]
        valid_vals = valid_gt[valid_gt > 0.01]
        if valid_vals.numel() > 0:
            vmin = float(torch.quantile(valid_vals, 0.02).item())
            vmax = float(torch.quantile(valid_vals, 0.98).item())
        else:
            vmin, vmax = 0.0, 2.0
        if vmax - vmin < 0.05:
            vmax = vmin + 0.5

        res_pred_series: list[float] = []
        res_gt_series: list[float] = []
        valid_frac_series: list[float] = []
        mae_cm_series: list[float] = []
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

                d_gt_f = gt_depth[f : f + 1]
                d_pr_f = pred_depth[f : f + 1]
                res_p, keep_p, _ = consistency.moving.residual_map(
                    d_now_b, d_pr_f, k, torch.linalg.inv(now_pose) @ pred_pose
                )
                res_g, keep_g, _ = consistency.moving.residual_map(
                    d_now_b, d_gt_f, k, torch.linalg.inv(now_pose) @ true_pose
                )
                valid_frac_series.append(float(keep_p.float().mean().item()))
                res_pred_series.append(
                    float(100.0 * res_p.abs()[keep_p].mean().item()) if bool(keep_p.any()) else 0.0
                )
                res_gt_series.append(
                    float(100.0 * res_g.abs()[keep_g].mean().item()) if bool(keep_g.any()) else 0.0
                )
                gt_valid_px = d_gt_f > 0.01
                mae_cm_series.append(
                    float(100.0 * (d_pr_f - d_gt_f).abs()[gt_valid_px].mean().item())
                    if bool(gt_valid_px.any())
                    else 0.0
                )
                frame_data[f] = {
                    "rgb": gt_rgb[f].permute(1, 2, 0).detach().cpu().numpy(),
                    "gt_depth": d_gt_f[0, 0].detach().cpu().numpy(),
                    "pred_depth": d_pr_f[0, 0].detach().cpu().numpy(),
                    "res_abs": res_p[0, 0].abs().detach().cpu().numpy(),
                    "keep": keep_p[0, 0].detach().cpu().numpy(),
                }

        vis_frames = _pick_vis_frames(usable_frames, self.MAX_VIS_FRAMES)
        ncols = len(vis_frames)
        fig1, axes1 = plt.subplots(4, ncols, figsize=(3.2 * ncols, 11.2), squeeze=False)
        for col, f in enumerate(vis_frames):
            fd = frame_data[f]
            gt_col = _colorize_depth(fd["gt_depth"], vmin, vmax)
            pr_col = _colorize_depth(fd["pred_depth"], vmin, vmax)
            res_col = _colorize_depth(fd["res_abs"], 0.0, 0.15, cmap_name="magma")
            overlay = np.where(fd["keep"][..., None], 0.55 * pr_col + 0.45 * res_col, pr_col)
            axes1[0, col].imshow(fd["rgb"])
            axes1[0, col].set_title(f"f={f} (step {consistency.action_step(f)})", fontsize=9)
            axes1[1, col].imshow(gt_col)
            axes1[2, col].imshow(pr_col)
            axes1[3, col].imshow(overlay)
            for r in range(4):
                axes1[r, col].set_xticks([])
                axes1[r, col].set_yticks([])
        fig1.suptitle(f"Depth-Action Consistency (moving) | {rig.name} (cam {cam_idx}) | Epoch {epoch}", fontsize=11)
        fig1.tight_layout(rect=(0, 0, 1, 0.96))
        writer.add_image(f"depth_action/{rig.name}/rgb_depth_and_robot_overlay", _figure_to_chw(fig1), epoch, dataformats="CHW")

        fig2, axes2 = plt.subplots(1, ncols, figsize=(3.2 * ncols, 3.3), squeeze=False)
        for col, f in enumerate(vis_frames):
            fd = frame_data[f]
            err_col = _colorize_depth(np.abs(fd["pred_depth"] - fd["gt_depth"]), 0.0, 0.25, cmap_name="magma")
            axes2[0, col].imshow(err_col)
            axes2[0, col].set_xticks([])
            axes2[0, col].set_yticks([])
            axes2[0, col].set_title(f"f={f} |MAE={mae_cm_series[usable_frames.index(f)]:.1f}cm", fontsize=9)
        fig2.suptitle(f"|D_pred - D_true| [0, 25cm] | {rig.name} | Epoch {epoch}", fontsize=10)
        fig2.tight_layout(rect=(0, 0, 1, 0.92))
        writer.add_image(f"depth_action/{rig.name}/depth_error_with_robot", _figure_to_chw(fig2), epoch, dataformats="CHW")

        fig3, ax_r = plt.subplots(1, 1, figsize=(5.2, 3.5))
        ax_r.plot(usable_frames, res_pred_series, marker="o", label="Pred action vs Pred depth")
        ax_r.plot(usable_frames, res_gt_series, marker="^", linestyle="--", label="GT action vs GT depth (sanity)")
        ax_r.axhline(tol * 100.0, color="green", linestyle=":", label=f"tolerance ({tol*100:.1f}cm)")
        ax_r.set_title(f"Warped Depth Residual (cm) | {rig.name}", fontsize=10)
        ax_r.set_xlabel("Future Frame Index")
        ax_r.set_ylabel("Residual (cm)")
        ax_r.grid(True, alpha=0.3)
        ax_r.legend(fontsize=8)
        fig3.tight_layout()
        writer.add_image(f"depth_action/{rig.name}/robot_vs_depth_metrics", _figure_to_chw(fig3), epoch, dataformats="CHW")

        writer.add_scalar(f"depth_action_debug/{rig.name}/mean_abs_residual_cm", float(np.mean(res_pred_series)), epoch)
        writer.add_scalar(f"depth_action_debug/{rig.name}/gt_sanity_residual_cm", float(np.mean(res_gt_series)), epoch)
        writer.add_scalar(f"depth_action_debug/{rig.name}/pred_depth_mae_cm", float(np.mean(mae_cm_series)), epoch)
        writer.add_scalar(f"depth_action_debug/{rig.name}/valid_fraction", float(np.mean(valid_frac_series)), epoch)
