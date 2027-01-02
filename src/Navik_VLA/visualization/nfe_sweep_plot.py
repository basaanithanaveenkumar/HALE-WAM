"""Side-by-side MeanFlow denoising quality sweep across NFE step counts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch import Tensor

from Navik_VLA.visualization.project_theme import ProjectPageTheme


class NfeSweepPlot:
    """Renders ``NFE = 1, 2, 4, 8`` predictions side-by-side with optional ground truth."""

    def __init__(self, theme: ProjectPageTheme | None = None) -> None:
        self.theme = theme or ProjectPageTheme()

    @staticmethod
    def _to_hwc(tensor: Tensor) -> Tensor:
        """Convert ``[3, H, W]`` or ``[1, 3, H, W]`` tensor in ``[0, 1]`` to ``[H, W, 3]``."""
        t = tensor.detach().float().cpu()
        if t.dim() == 4 and t.size(0) == 1:
            t = t[0]
        if t.dim() != 3 or t.size(0) != 3:
            raise ValueError(f"Expected [3, H, W] or [1, 3, H, W], got shape {tuple(tensor.shape)}")
        return t.clamp(0.0, 1.0).permute(1, 2, 0)

    def render(
        self,
        output_dir: Path,
        samples_by_nfe: dict[int, Tensor],
        gt_rgb: Tensor | None = None,
        *,
        title: str | None = None,
        filename: str = "nfe_sweep.webp",
    ) -> Path:
        """Render ``nfe_sweep.webp`` ordered by ascending NFE step count."""
        if not samples_by_nfe:
            raise ValueError("samples_by_nfe must be non-empty")
        items = sorted(samples_by_nfe.items(), key=lambda kv: int(kv[0]))
        parsed_imgs = [(int(nfe), self._to_hwc(img)) for nfe, img in items]
        gt_hwc = self._to_hwc(gt_rgb) if gt_rgb is not None else None
        cols = len(parsed_imgs) + (1 if gt_hwc is not None else 0)
        fig, axes = plt.subplots(1, cols, figsize=(2.6 * cols, 2.9), squeeze=False)
        for idx, (nfe, img_hwc) in enumerate(parsed_imgs):
            ax = axes[0, idx]
            ax.imshow(img_hwc.numpy())
            ax.set_title(f"NFE = {nfe}", color=self.theme.WINE, fontsize=10, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(self.theme.SPINE)
        if gt_hwc is not None:
            ax = axes[0, -1]
            ax.imshow(gt_hwc.numpy())
            ax.set_title("Ground Truth", color=self.theme.SLATE, fontsize=10, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(self.theme.SPINE)
        fig.suptitle(
            title or "MeanFlow Denoising Quality vs. NFE Steps",
            color=self.theme.WINE,
            fontsize=11,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        return self.theme.save_webp(fig, Path(output_dir) / filename)
