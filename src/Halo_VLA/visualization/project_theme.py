"""Frozen HALE-WAM project-page palette and matplotlib styling helper."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402


class ProjectPageTheme:
    """Applies the warm light-red HALE-WAM project-page theme to matplotlib figures."""

    INK = "#35171a"
    MUTED = "#6d4a4c"
    RED = "#b81d2c"
    WINE = "#701329"
    ROSE = "#d99ca2"
    CORAL = "#e2674f"
    SLATE = "#4d5873"
    BLUE = "#2c7bb6"
    PAPER = "#ffffff"
    GRID = "#efe5e2"
    SPINE = "#c8b8b5"

    def apply_axes(
        self,
        ax: Axes,
        title: str,
        xlabel: str = "",
        ylabel: str = "",
    ) -> None:
        """Style ``ax`` to match ``fk_residuals_per_camera.webp``."""
        ax.set_facecolor(self.PAPER)
        ax.set_title(title, color=self.WINE, fontsize=11, fontweight="bold", pad=8)
        if xlabel:
            ax.set_xlabel(xlabel, color=self.MUTED, fontsize=9)
        if ylabel:
            ax.set_ylabel(ylabel, color=self.MUTED, fontsize=9)
        ax.grid(True, color=self.GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(self.SPINE)
        ax.spines["bottom"].set_color(self.SPINE)
        ax.tick_params(colors=self.MUTED, labelsize=8)

    def save_webp(self, fig: Figure, path: Path, dpi: int = 160) -> Path:
        """Save ``fig`` as a WebP image, always closing ``fig``, and return ``path``."""
        if dpi <= 0:
            raise ValueError(f"dpi must be > 0, got {dpi}")
        out = Path(path)
        buf = BytesIO()
        try:
            fig.patch.set_facecolor(self.PAPER)
            fig.savefig(buf, format="png", dpi=dpi, facecolor=self.PAPER, bbox_inches="tight", pad_inches=0.18)
        finally:
            plt.close(fig)
        out.parent.mkdir(parents=True, exist_ok=True)
        buf.seek(0)
        with Image.open(buf) as img:
            img.convert("RGB").save(out, format="WEBP", quality=92, method=4)
        return out
