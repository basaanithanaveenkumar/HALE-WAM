"""Judge score against true lift, one dot per frame."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from Navik_VLA.core.exceptions import DatasetNotFoundError  # noqa: E402


class FidelityPlot:
    """Reads ``fidelity.json`` written by the probe stage."""

    def render(self, run_dir: str | Path, path: str | Path) -> Path:
        source = Path(run_dir) / "fidelity.json"
        if not source.is_file():
            raise DatasetNotFoundError(f"no probe at {source}; run the probe stage first")
        data = json.loads(source.read_text())
        figure, axis = plt.subplots(figsize=(5.5, 4), dpi=110)
        axis.scatter([v * 100 for v in data["lifts"]], data["scores"], color="#2a78d6", s=28)
        axis.set_xlabel("true bar lift (cm)")
        axis.set_ylabel("judge score")
        axis.set_title(f"Spearman {data['spearman']:.2f}, AUC {data['auc']:.2f}")
        axis.grid(alpha=0.25)
        figure.tight_layout()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path)
        plt.close(figure)
        return Path(path)
