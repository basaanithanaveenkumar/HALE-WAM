"""The study as one figure: score against the number of ODE steps."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from Navik_VLA.visualization.showcase import palette as color  # noqa: E402
from Navik_VLA.visualization.stepstudy.study_result import StudyResult  # noqa: E402


class StudyChart:
    """Two panels: closeness to the recorded frame, and closeness to the arm's own converged sample."""

    #: the colour of each arm, in the order of the arms
    COLORS = (color.ACTION.strong, color.FUTURE.strong, color.VIDEO.strong, color.STATE.strong)

    def save(self, result: StudyResult, path: str | Path) -> None:
        """Write the figure as a PNG."""
        figure, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=130)
        panels = (("truth", "against the recorded frame (what both models were trained to produce)"),
                  ("self", f"against the model's own converged sample ({result.reference_steps} steps)"))
        for axis, (metric, title) in zip(axes, panels):
            mean, sem = result.mean(metric), result.sem(metric)
            for a, label in enumerate(result.labels):
                tint = tuple(v / 255 for v in self.COLORS[a % len(self.COLORS)])
                axis.errorbar(result.steps, mean[a], yerr=sem[a], color=tint, marker="o", lw=2.4, capsize=3, label=label)
            axis.set_xscale("log", base=2)
            axis.set_xticks(result.steps, [str(n) for n in result.steps])
            axis.set_xlabel("ODE steps")
            axis.set_ylabel("PSNR (dB), higher is closer")
            axis.set_title(title, fontsize=10.5)
            axis.grid(alpha=0.25)
        axes[0].legend(fontsize=9, loc="best")
        figure.suptitle("Score by number of ODE steps (mean, error bars: standard error over moments)", fontsize=12)
        figure.tight_layout()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path)
        plt.close(figure)
