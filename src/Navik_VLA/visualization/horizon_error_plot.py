"""Per-horizon RGB and depth error curves in the HALE-WAM project-page theme."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import Tensor
from torch.nn import functional

from Navik_VLA.visualization.project_theme import ProjectPageTheme


class HorizonErrorPlot:
    """Computes and plots L1 RGB, PSNR, SSIM, and optional Depth MAE across future frames."""

    def __init__(self, theme: ProjectPageTheme | None = None) -> None:
        self.theme = theme or ProjectPageTheme()

    @staticmethod
    def _to_bfchw(tensor: Tensor) -> Tensor:
        """Normalize ``[F, C, H, W]`` or ``[B, F, C, H, W]`` to ``[B, F, C, H, W]`` float."""
        if tensor.dim() == 4:
            return tensor.unsqueeze(0).detach().float().cpu()
        if tensor.dim() == 5:
            return tensor.detach().float().cpu()
        raise ValueError(f"Expected 4-D or 5-D tensor, got shape {tuple(tensor.shape)}")

    @staticmethod
    def _ssim_frame(pred: Tensor, target: Tensor) -> float:
        """Compute mean SSIM between ``[B, 3, H, W]`` tensors in ``[0, 1]``."""
        c1, c2 = 0.01**2, 0.03**2
        mu_p = functional.avg_pool2d(pred, 3, stride=1, padding=1)
        mu_t = functional.avg_pool2d(target, 3, stride=1, padding=1)
        sigma_p = functional.avg_pool2d(pred * pred, 3, stride=1, padding=1) - mu_p * mu_p
        sigma_t = functional.avg_pool2d(target * target, 3, stride=1, padding=1) - mu_t * mu_t
        sigma_pt = functional.avg_pool2d(pred * target, 3, stride=1, padding=1) - mu_p * mu_t
        num = (2.0 * mu_p * mu_t + c1) * (2.0 * sigma_pt + c2)
        den = (mu_p * mu_p + mu_t * mu_t + c1) * (sigma_p + sigma_t + c2)
        return float((num / den.clamp(min=1e-8)).mean().item())

    def compute_horizon_metrics(
        self,
        pred_rgb: Tensor,
        gt_rgb: Tensor,
        pred_depth: Tensor | None = None,
        gt_depth: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, list[float]]:
        """Compute per-frame ``l1_rgb``, ``psnr``, ``ssim``, and optional ``depth_mae``."""
        pred = self._to_bfchw(pred_rgb).clamp(0.0, 1.0)
        gt = self._to_bfchw(gt_rgb).clamp(0.0, 1.0)
        if pred.shape != gt.shape:
            raise ValueError(f"pred_rgb shape {tuple(pred.shape)} != gt_rgb shape {tuple(gt.shape)}")
        horizon = pred.size(1)
        if horizon < 1:
            raise ValueError("Horizon length F must be >= 1")

        l1_list, psnr_list, ssim_list = [], [], []
        for idx in range(horizon):
            p_f, g_f = pred[:, idx], gt[:, idx]
            l1 = float((p_f - g_f).abs().mean().item())
            mse = float(((p_f - g_f) ** 2).mean().item())
            psnr = 60.0 if mse < 1e-12 else min(60.0, -10.0 * math.log10(mse))
            l1_list.append(l1)
            psnr_list.append(psnr)
            ssim_list.append(self._ssim_frame(p_f, g_f))

        out: dict[str, list[float]] = {"l1_rgb": l1_list, "psnr": psnr_list, "ssim": ssim_list}
        if pred_depth is not None and gt_depth is not None:
            pd, gd = self._to_bfchw(pred_depth), self._to_bfchw(gt_depth)
            if pd.shape != gd.shape or pd.size(1) != horizon:
                raise ValueError(f"Depth shapes {tuple(pd.shape)} vs {tuple(gd.shape)} incompatible with F={horizon}")
            vm = self._to_bfchw(valid_mask).clamp(0.0, 1.0) if valid_mask is not None else torch.ones_like(gd)
            depth_mae = []
            for idx in range(horizon):
                w = vm[:, idx]
                err = ((pd[:, idx] - gd[:, idx]).abs() * w).sum() / w.sum().clamp(min=1.0)
                depth_mae.append(float(err.item()))
            out["depth_mae"] = depth_mae
        return out

    def render(
        self,
        output_dir: Path,
        pred_rgb: Tensor,
        gt_rgb: Tensor,
        *,
        pred_depth: Tensor | None = None,
        gt_depth: Tensor | None = None,
        valid_mask: Tensor | None = None,
        dt_seconds: float = 0.5,
        title: str | None = None,
        filename: str = "horizon_error.webp",
    ) -> Path:
        """Render ``horizon_error.webp`` across future timestamps."""
        metrics = self.compute_horizon_metrics(pred_rgb, gt_rgb, pred_depth, gt_depth, valid_mask)
        horizon = len(metrics["l1_rgb"])
        times = [(i + 1) * float(dt_seconds) for i in range(horizon)]

        fig, (ax_err, ax_sim, ax_psnr) = plt.subplots(1, 3, figsize=(15.0, 3.8))
        ax_err.plot(times, metrics["l1_rgb"], marker="o", color=self.theme.RED, linewidth=2.0, label="RGB L1")
        if "depth_mae" in metrics:
            ax_err.plot(times, metrics["depth_mae"], marker="s", color=self.theme.SLATE, linewidth=1.8, label="Depth MAE")
        self.theme.apply_axes(ax_err, title or "Error vs. Prediction Horizon", xlabel="Horizon (s)", ylabel="MAE / L1 (lower better)")
        ax_err.legend(frameon=False, fontsize=8)

        ax_sim.plot(times, metrics["ssim"], marker="o", color=self.theme.BLUE, linewidth=2.0, label="SSIM")
        self.theme.apply_axes(ax_sim, "Structural Similarity (SSIM)", xlabel="Horizon (s)", ylabel="SSIM (higher better)")
        ax_sim.set_ylim(0.0, 1.0)
        ax_sim.legend(frameon=False, fontsize=8)

        ax_psnr.plot(times, metrics["psnr"], marker="o", color=self.theme.WINE, linewidth=2.0, label="PSNR")
        self.theme.apply_axes(ax_psnr, "Peak Signal-to-Noise Ratio (PSNR)", xlabel="Horizon (s)", ylabel="PSNR (dB, higher better)")
        ax_psnr.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        return self.theme.save_webp(fig, Path(output_dir) / filename)
