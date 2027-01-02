"""An animation: the camera before and after PPO, with the judge score and true lift."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from Navik_VLA.core.exceptions import DatasetNotFoundError  # noqa: E402


class RewardFilm:
    """Reads ``before.npz`` and ``after.npz`` of a run folder and writes a looping GIF."""

    SCORE_COLOUR, LIFT_COLOUR = "#2a78d6", "#e8590c"

    def render(self, run_dir: str | Path, path: str | Path) -> Path:
        """Raises :class:`DatasetNotFoundError` when the run has not been trained yet."""
        runs = [self._load(Path(run_dir) / f"{name}.npz") for name in ("before", "after")]
        top_lift = max(10.0, max(run["lifts"].max() for run in runs) * 100 * 1.15)
        pictures = [self._picture(runs, k, top_lift) for k in range(len(runs[0]["frames"]))]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # The last picture stays longer, so the loop has a visible end.
        durations = [250] * (len(pictures) - 1) + [1500]
        pictures[0].save(
            path, save_all=True, append_images=pictures[1:], duration=durations, loop=0
        )
        return path

    @staticmethod
    def _load(path: Path) -> dict[str, np.ndarray]:
        if not path.is_file():
            raise DatasetNotFoundError(f"no episode at {path}; run the train stage first")
        with np.load(path) as data:
            return {key: data[key] for key in data.files}

    def _picture(self, runs: list[dict], k: int, top_lift: float) -> Image.Image:
        figure, axes = plt.subplots(
            2, 2, figsize=(8, 6), dpi=90, gridspec_kw={"height_ratios": [1.5, 1]}
        )
        for column, (run, title) in enumerate(zip(runs, ("before PPO", "after PPO"))):
            steps = run["score_steps"] + 1
            lift = run["lifts"][run["score_steps"]] * 100
            camera, curve = axes[0, column], axes[1, column]
            camera.imshow(run["frames"][k])
            camera.set_title(f"{title}: step {steps[k]}")
            camera.axis("off")

            curve.plot(steps[: k + 1], run["scores"][: k + 1], color=self.SCORE_COLOUR, lw=2)
            curve.set_xlim(0, steps[-1])
            curve.set_ylim(0, 1)
            curve.set_xlabel("environment step")
            curve.set_ylabel("judge score (reward)", color=self.SCORE_COLOUR)
            height = curve.twinx()
            height.plot(steps[: k + 1], lift[: k + 1], color=self.LIFT_COLOUR, lw=2, ls="--")
            height.set_ylim(-1, top_lift)
            height.set_ylabel("true bar lift, cm (dashed)", color=self.LIFT_COLOUR)
        figure.tight_layout()
        figure.canvas.draw()
        picture = Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())
        plt.close(figure)
        return picture
