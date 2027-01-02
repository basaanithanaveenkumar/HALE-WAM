"""4-column strip showing GT, Pred, |Pred - GT| heatmap, and MotionWeightedLoss mask."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch import Tensor

from Navik_VLA.visualization.project_theme import ProjectPageTheme


class PredictionErrorStrip:
    """Renders per-frame ``GT | Pred | |Pred - GT| | Motion Weight`` strips."""

    def __init__(self, theme: ProjectPageTheme | None = None) -> None:
        self.theme = theme or ProjectPageTheme()

    @staticmethod
    def _to_fchw(tensor: Tensor) -> Tensor:
        """Normalize ``[C, H, W]``, ``[F, C, H, W]``, or ``[B, F, C, H, W]`` to ``[F, C, H, W]``."""
        if tensor.dim() == 3:
            return tensor.unsqueeze(0).detach().float().cpu()
        if tensor.dim() == 4:
            return tensor.detach().float().cpu()
        if tensor.dim() == 5:
            return tensor[0].detach().float().cpu()
        raise ValueError(f"Expected 3-D, 4-D, or 5-D tensor, got shape {tuple(tensor.shape)}")

    def compute_motion_weights(
        self,
        gt_rgb: Tensor,
        present_rgb: Tensor,
        alpha: float = 4.0,
        tau: float = 0.15,
    ) -> Tensor:
        """Compute ``w = 1 + alpha * clamp(|gt - present| / tau, 0, 1)`` as ``[F, 1, H, W]``."""
        if alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if tau <= 0.0:
            raise ValueError(f"tau must be > 0, got {tau}")
        gt = self._to_fchw(gt_rgb)
        pres = self._to_fchw(present_rgb)
        if pres.size(0) == 1 and gt.size(0) > 1:
            pres = pres.expand(gt.size(0), -1, -1, -1)
        if gt.shape != pres.shape:
            raise ValueError(f"gt_rgb shape {tuple(gt.shape)} != present_rgb shape {tuple(pres.shape)}")
        delta = (gt - pres).abs().mean(dim=1, keepdim=True)  # (F, 1, H, W)
        return 1.0 + float(alpha) * (delta / float(tau)).clamp(0.0, 1.0)

    def render(
        self,
        output_dir: Path,
        present_rgb: Tensor,
        pred_rgb: Tensor,
        gt_rgb: Tensor,
        *,
        alpha: float = 4.0,
        tau: float = 0.15,
        dt_seconds: float = 0.5,
        max_frames: int = 4,
        title: str | None = None,
        filename: str = "prediction_error_strip.webp",
    ) -> Path:
        """Render ``prediction_error_strip.webp`` for up to ``max_frames`` future frames."""
        pred = self._to_fchw(pred_rgb).clamp(0.0, 1.0)
        gt = self._to_fchw(gt_rgb).clamp(0.0, 1.0)
        if pred.shape != gt.shape:
            raise ValueError(f"pred_rgb shape {tuple(pred.shape)} != gt_rgb shape {tuple(gt.shape)}")
        weights = self.compute_motion_weights(gt, present_rgb, alpha=alpha, tau=tau)
        n_rows = min(pred.size(0), max(1, int(max_frames)))
        err_map = (pred - gt).abs().mean(dim=1)  # (F, H, W)

        fig, axes = plt.subplots(n_rows, 4, figsize=(10.5, 2.5 * n_rows), squeeze=False)
        headers = ("Ground Truth", "Predicted RGB", "|Pred − GT|", f"Motion Weight (α={alpha:g})")
        for r in range(n_rows):
            t_lbl = f"+{(r + 1) * float(dt_seconds):.2f}s"
            axes[r, 0].imshow(gt[r].permute(1, 2, 0).numpy())
            axes[r, 0].set_ylabel(t_lbl, color=self.theme.WINE, fontsize=9, fontweight="bold")
            axes[r, 1].imshow(pred[r].permute(1, 2, 0).numpy())
            axes[r, 2].imshow(err_map[r].numpy(), cmap="Reds", vmin=0.0, vmax=0.5)
            axes[r, 3].imshow(weights[r, 0].numpy(), cmap="YlOrRd", vmin=1.0, vmax=1.0 + max(alpha, 1e-3))
            for c in range(4):
                ax = axes[r, c]
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color(self.theme.SPINE)
                if r == 0:
                    ax.set_title(headers[c], color=self.theme.WINE, fontsize=10, fontweight="bold")
        if title:
            fig.suptitle(title, color=self.theme.WINE, fontsize=12, fontweight="bold", y=1.01)
        fig.tight_layout()
        return self.theme.save_webp(fig, Path(output_dir) / filename)
