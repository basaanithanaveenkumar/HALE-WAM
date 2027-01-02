"""Matplotlib figure rendering helpers for depth-action consistency TensorBoard logs."""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402


class DepthFigurePlotter:
    """Creates RGB/depth/overlay comparison panels, error maps, and residual curves."""

    @staticmethod
    def figure_to_chw(fig: plt.Figure) -> torch.Tensor:
        """Render a matplotlib figure to a float32 ``[3, H, W]`` tensor in ``[0, 1]``."""
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.float32) / 255.0
        rgb = rgba[..., :3].copy()
        plt.close(fig)
        return torch.from_numpy(rgb).permute(2, 0, 1).contiguous()

    @staticmethod
    def colorize_depth(depth_m: np.ndarray, vmin: float, vmax: float, cmap_name: str = "inferno") -> np.ndarray:
        """Normalize a 2-D depth map (metres) to ``[0, 1]`` and apply a matplotlib colormap."""
        denom = max(vmax - vmin, 1e-5)
        normed = np.clip((depth_m - vmin) / denom, 0.0, 1.0)
        cmap = matplotlib.colormaps[cmap_name]
        rgb = cmap(normed)[..., :3].astype(np.float32)
        invalid = ~np.isfinite(depth_m) | (depth_m <= 0.0)
        rgb[invalid] = 0.0
        return rgb

    @staticmethod
    def pick_vis_frames(usable_frames: list[int], max_frames: int = 4) -> list[int]:
        """Select up to ``max_frames`` evenly spaced frame indices."""
        if len(usable_frames) <= max_frames:
            return list(usable_frames)
        idxs = np.linspace(0, len(usable_frames) - 1, max_frames, dtype=int)
        return [usable_frames[int(i)] for i in idxs]

    @staticmethod
    def depth_bounds(gt_depth: torch.Tensor, usable_frames: list[int]) -> tuple[float, float]:
        """Compute robust ``(vmin, vmax)`` display quantiles across usable frames."""
        valid_gt = gt_depth[usable_frames]
        valid_vals = valid_gt[valid_gt > 0.01]
        if valid_vals.numel() > 0:
            vmin = float(torch.quantile(valid_vals, 0.02).item())
            vmax = float(torch.quantile(valid_vals, 0.98).item())
        else:
            vmin, vmax = 0.0, 2.0
        if vmax - vmin < 0.05:
            vmax = vmin + 0.5
        return vmin, vmax

    @classmethod
    def emit_static_panels(
        cls,
        writer: Any,
        epoch: int,
        consistency: Any,
        rig: Any,
        usable_frames: list[int],
        frame_data: dict[int, dict[str, np.ndarray]],
        *,
        h: int,
        w: int,
        vmin: float,
        vmax: float,
        tol: float,
        dyn_thr: float,
        z_fk_series: list[float],
        d_pred_series: list[float],
        d_true_series: list[float],
        res_pred_series: list[float],
        res_gt_series: list[float],
        mae_cm_series: list[float],
        max_vis_frames: int,
    ) -> None:
        """Render and log all static-camera TensorBoard images and video."""
        vis_frames = cls.pick_vis_frames(usable_frames, max_vis_frames)
        ncols = len(vis_frames)
        fig1, axes1 = plt.subplots(4, ncols, figsize=(3.2 * ncols, 11.2), squeeze=False)
        row_titles = [
            "RGB + Robot Movement\n(lime=GT, mag=Pred, line=move)",
            f"GT Depth [{vmin:.2f}, {vmax:.2f}m]",
            f"Pred Depth [{vmin:.2f}, {vmax:.2f}m]",
            f"Pred Depth + Robot Overlay\n(g<{tol*100:.1f} y<{dyn_thr*100:.1f} r>={dyn_thr*100:.1f}cm)",
        ]
        for col, f in enumerate(vis_frames):
            fd = frame_data[f]
            gt_col = cls.colorize_depth(fd["gt_depth"], vmin, vmax)
            pr_col = cls.colorize_depth(fd["pred_depth"], vmin, vmax)
            vis = fd["vis"]
            uv_n, uv_t, uv_p = fd["uv_now"][vis], fd["uv_true"][vis], fd["uv_pred"][vis]
            res_abs = fd["res_abs"][vis]
            ax = axes1[0, col]
            ax.imshow(fd["rgb"])
            if len(uv_p) > 0:
                ax.add_collection(LineCollection(np.stack([uv_n, uv_p], axis=1), colors="cyan", linewidths=0.7, alpha=0.6))
                ax.scatter(uv_t[:, 0], uv_t[:, 1], s=7, c="lime", alpha=0.85, linewidths=0)
                ax.scatter(uv_p[:, 0], uv_p[:, 1], s=7, c="magenta", alpha=0.85, linewidths=0)
            ax.set_title(f"f={f} (step {consistency.action_step(f)})", fontsize=9)
            axes1[1, col].imshow(gt_col)
            axes1[2, col].imshow(pr_col)
            ax3 = axes1[3, col]
            ax3.imshow(pr_col)
            if len(uv_p) > 0:
                colors = np.where(
                    res_abs[:, None] < tol,
                    np.array([[0.0, 1.0, 0.2]]),
                    np.where(res_abs[:, None] < dyn_thr, np.array([[1.0, 0.9, 0.0]]), np.array([[1.0, 0.15, 0.15]])),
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
        writer.add_image(f"depth_action/{rig.name}/rgb_depth_and_robot_overlay", cls.figure_to_chw(fig1), epoch, dataformats="CHW")

        video_frames = [
            np.clip(np.concatenate([frame_data[f]["rgb"], cls.colorize_depth(frame_data[f]["gt_depth"], vmin, vmax), cls.colorize_depth(frame_data[f]["pred_depth"], vmin, vmax)], axis=1), 0.0, 1.0)
            for f in usable_frames
        ]
        if hasattr(writer, "add_video") and video_frames:
            vid = torch.from_numpy(np.stack(video_frames, axis=0)).permute(0, 3, 1, 2).unsqueeze(0).float()
            writer.add_video(f"depth_action/{rig.name}/overlay_video", vid, epoch, fps=2)

        fig2, axes2 = plt.subplots(1, ncols, figsize=(3.2 * ncols, 3.3), squeeze=False)
        for col, f in enumerate(vis_frames):
            fd = frame_data[f]
            err_col = cls.colorize_depth(np.abs(fd["pred_depth"] - fd["gt_depth"]), 0.0, 0.25, cmap_name="magma")
            ax = axes2[0, col]
            ax.imshow(err_col)
            if np.any(fd["vis"]):
                uv_p = fd["uv_pred"][fd["vis"]]
                ax.scatter(uv_p[:, 0], uv_p[:, 1], s=8, c="cyan", alpha=0.9, linewidths=0)
            ax.set_xlim(0, w)
            ax.set_ylim(h, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"f={f} |MAE={mae_cm_series[usable_frames.index(f)]:.1f}cm", fontsize=9)
        fig2.suptitle(f"|D_pred - D_true| [0, 25cm] + Pred Robot Points | {rig.name} | Epoch {epoch}", fontsize=10)
        fig2.tight_layout(rect=(0, 0, 1, 0.92))
        writer.add_image(f"depth_action/{rig.name}/depth_error_with_robot", cls.figure_to_chw(fig2), epoch, dataformats="CHW")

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
        writer.add_image(f"depth_action/{rig.name}/robot_vs_depth_metrics", cls.figure_to_chw(fig3), epoch, dataformats="CHW")

    @classmethod
    def emit_moving_panels(
        cls,
        writer: Any,
        epoch: int,
        consistency: Any,
        cam_idx: int,
        rig: Any,
        usable_frames: list[int],
        frame_data: dict[int, dict[str, np.ndarray]],
        *,
        vmin: float,
        vmax: float,
        tol: float,
        res_pred_series: list[float],
        res_gt_series: list[float],
        mae_cm_series: list[float],
        max_vis_frames: int,
    ) -> None:
        """Render and log all moving-camera TensorBoard images."""
        vis_frames = cls.pick_vis_frames(usable_frames, max_vis_frames)
        ncols = len(vis_frames)
        fig1, axes1 = plt.subplots(4, ncols, figsize=(3.2 * ncols, 11.2), squeeze=False)
        for col, f in enumerate(vis_frames):
            fd = frame_data[f]
            gt_col = cls.colorize_depth(fd["gt_depth"], vmin, vmax)
            pr_col = cls.colorize_depth(fd["pred_depth"], vmin, vmax)
            res_col = cls.colorize_depth(fd["res_abs"], 0.0, 0.15, cmap_name="magma")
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
        writer.add_image(f"depth_action/{rig.name}/rgb_depth_and_robot_overlay", cls.figure_to_chw(fig1), epoch, dataformats="CHW")

        fig2, axes2 = plt.subplots(1, ncols, figsize=(3.2 * ncols, 3.3), squeeze=False)
        for col, f in enumerate(vis_frames):
            fd = frame_data[f]
            err_col = cls.colorize_depth(np.abs(fd["pred_depth"] - fd["gt_depth"]), 0.0, 0.25, cmap_name="magma")
            axes2[0, col].imshow(err_col)
            axes2[0, col].set_xticks([])
            axes2[0, col].set_yticks([])
            axes2[0, col].set_title(f"f={f} |MAE={mae_cm_series[usable_frames.index(f)]:.1f}cm", fontsize=9)
        fig2.suptitle(f"|D_pred - D_true| [0, 25cm] | {rig.name} | Epoch {epoch}", fontsize=10)
        fig2.tight_layout(rect=(0, 0, 1, 0.92))
        writer.add_image(f"depth_action/{rig.name}/depth_error_with_robot", cls.figure_to_chw(fig2), epoch, dataformats="CHW")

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
        writer.add_image(f"depth_action/{rig.name}/robot_vs_depth_metrics", cls.figure_to_chw(fig3), epoch, dataformats="CHW")
