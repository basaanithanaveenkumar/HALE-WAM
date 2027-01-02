"""Project-page-themed loss curve and weighted loss-share stacked area plot."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Navik_VLA.visualization.project_theme import ProjectPageTheme

_MAIN_RE = re.compile(
    r"(?:Epoch\s+(\d+)\s+\|\s+)?Step\s+(\d+)/(\d+)\s+\|\s+lang=([0-9.eE+-]+)\s+act=([0-9.eE+-]+)\s+vis=([0-9.eE+-]+)"
    r"\s*\(flow_mse=([0-9.eE+-]+)\s+perc=([0-9.eE+-]+)\s+ssim=([0-9.eE+-]+)\s+temp=([0-9.eE+-]+)\)"
    r"\s+total=([0-9.eE+-]+)"
)
_WM_RE = re.compile(
    r"(?<!epoch_avg )world_model:\s+rgb=([0-9.eE+-]+)\s+dino=([0-9.eE+-]+)\s+depth=([0-9.eE+-]+)"
)


class LossSharePlot:
    """Parses ``train.log`` and renders loss curves alongside weighted loss-share %."""

    def __init__(self, theme: ProjectPageTheme | None = None) -> None:
        self.theme = theme or ProjectPageTheme()

    def parse_train_log(self, log_path: Path) -> list[dict[str, float]]:
        """Parse step-level training and world-model scalars from ``log_path``."""
        path = Path(log_path)
        if not path.is_file():
            return []
        rows: list[dict[str, float]] = []
        epoch_offset = 0.0
        prev_local_step = -1.0
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = _MAIN_RE.search(line)
            if m:
                epoch_str = m.group(1)
                local_step = float(m.group(2))
                steps_per_epoch = float(m.group(3))
                if epoch_str is not None:
                    epoch_idx = int(epoch_str)
                    cum_step = (epoch_idx - 1) * steps_per_epoch + local_step  # monotonic global micro-step
                else:
                    if local_step < prev_local_step:
                        epoch_offset += max(prev_local_step, steps_per_epoch)  # rollover only on strict reset
                    cum_step = epoch_offset + local_step
                prev_local_step = local_step
                rows.append(
                    {
                        "step": cum_step,
                        "lang": float(m.group(4)),
                        "act": float(m.group(5)),
                        "vis": float(m.group(6)),
                        "flow_mse": float(m.group(7)),
                        "perc": float(m.group(8)),
                        "ssim": float(m.group(9)),
                        "temp": float(m.group(10)),
                        "total": float(m.group(11)),
                    }
                )
                continue
            w = _WM_RE.search(line)
            if w and rows:
                rows[-1]["rgb"] = float(w.group(1))
                rows[-1]["dino"] = float(w.group(2))
                rows[-1]["depth"] = float(w.group(3))
        return rows

    def render(
        self,
        output_dir: Path,
        log_path: Path,
        *,
        title: str | None = None,
        filename: str = "loss_share.webp",
    ) -> Path | None:
        """Render ``loss_share.webp`` from ``log_path`` or return ``None`` if no rows exist."""
        rows = self.parse_train_log(log_path)
        if not rows:
            return None
        steps = np.array([r["step"] for r in rows], dtype=np.float64)
        lang = np.array([r["lang"] for r in rows], dtype=np.float64)
        act = np.array([r["act"] for r in rows], dtype=np.float64)
        vis = np.array([r["vis"] for r in rows], dtype=np.float64)
        total = np.maximum(lang + act + vis, 1e-8)

        fig, (ax_top, ax_share) = plt.subplots(1, 2, figsize=(11.5, 4.0))
        ax_top.plot(steps, lang, color=self.theme.SLATE, linewidth=1.8, label="lang")
        ax_top.plot(steps, act, color=self.theme.BLUE, linewidth=1.8, label="act")
        ax_top.plot(steps, vis, color=self.theme.RED, linewidth=2.0, label="vis")
        self.theme.apply_axes(
            ax_top,
            title or "Training Losses by Component",
            xlabel="Step",
            ylabel="Loss",
        )
        ax_top.legend(frameon=False, fontsize=8)

        ax_share.stackplot(
            steps,
            100.0 * lang / total,
            100.0 * act / total,
            100.0 * vis / total,
            labels=["lang %", "act %", "vis %"],
            colors=[self.theme.SLATE, self.theme.ROSE, self.theme.RED],
            alpha=0.9,
        )
        ax_share.set_ylim(0.0, 100.0)
        self.theme.apply_axes(
            ax_share,
            "Unweighted Loss Share (%)",
            xlabel="Step",
            ylabel="Share (%)",
        )
        ax_share.legend(frameon=False, fontsize=8, loc="upper right")
        fig.tight_layout()
        return self.theme.save_webp(fig, Path(output_dir) / filename)
