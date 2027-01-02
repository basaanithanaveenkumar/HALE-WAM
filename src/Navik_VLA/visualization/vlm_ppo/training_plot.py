"""PPO curves of one or more runs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from Navik_VLA.core.exceptions import DatasetNotFoundError  # noqa: E402


class TrainingPlot:
    """Judge score (what PPO maximises), true lift and success, per iteration."""

    PANELS = (
        ("judge_score", "judge score (reward)", 1.0),
        ("final_lift", "true final lift (cm)", 100.0),
        ("success_rate", "success rate (%)", 100.0),
    )
    COLOURS = ("#2a78d6", "#e8590c", "#2f9e44", "#7048e8")

    def render(self, run_dirs: dict[str, str | Path], path: str | Path) -> Path:
        """``run_dirs`` maps a legend label to a folder holding ``results.json``."""
        figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), dpi=110)
        for (label, run_dir), colour in zip(run_dirs.items(), self.COLOURS):
            results = Path(run_dir) / "results.json"
            if not results.is_file():
                raise DatasetNotFoundError(f"no results at {results}; run the train stage first")
            history = json.loads(results.read_text())["history"]
            x = [row["iteration"] for row in history]
            for axis, (key, _, scale) in zip(axes, self.PANELS):
                axis.plot(x, [row[key] * scale for row in history], color=colour, lw=2, label=label)
        for axis, (_, title, _) in zip(axes, self.PANELS):
            axis.set_title(title)
            axis.set_xlabel("PPO iteration")
            axis.grid(alpha=0.25)
        axes[0].legend(frameon=False)
        figure.suptitle("Training episodes (with exploration noise)")
        figure.tight_layout()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path)
        plt.close(figure)
        return Path(path)
