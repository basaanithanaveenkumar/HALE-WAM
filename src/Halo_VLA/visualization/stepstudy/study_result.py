"""The numbers of a study, and what can be read from them."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class StudyResult:
    """PSNR of every sample, for every arm and step count.

    Attributes:
        labels: the arms, in order.
        steps: the step counts, ascending.
        truth_db: ``[A, S, M, F, K]`` PSNR (dB) against the recorded frame, for ``A`` arms, ``S`` step
            counts, ``M`` moments, ``F`` frames per moment and ``K`` noise seeds.
        self_db: the same shape, PSNR against the arm's own converged sample.
        reference_steps: steps of that converged sample.
    """

    labels: list[str]
    steps: tuple[int, ...]
    truth_db: np.ndarray
    self_db: np.ndarray
    reference_steps: int

    METRICS = ("truth", "self")

    def _scores(self, metric: str) -> np.ndarray:
        if metric not in self.METRICS:
            raise ValueError(f"metric must be one of {self.METRICS}, got {metric!r}")
        return self.truth_db if metric == "truth" else self.self_db

    def mean(self, metric: str) -> np.ndarray:
        """``[A, S]``: the mean over moments of each moment's mean over frames and seeds."""
        return self._scores(metric).mean(axis=(3, 4)).mean(axis=2)

    def sem(self, metric: str) -> np.ndarray:
        """``[A, S]``: standard error over moments, which is the honest unit: frames and seeds of one moment are alike."""
        per_moment = self._scores(metric).mean(axis=(3, 4))  # [A, S, M]
        return per_moment.std(axis=2, ddof=1) / np.sqrt(per_moment.shape[2])

    def steps_within(self, metric: str, arm: int, tolerance_db: float = 0.5) -> int:
        """Fewest steps whose mean score is within ``tolerance_db`` of the arm's best over all step counts."""
        mean = self.mean(metric)[arm]
        return next(n for n, score in zip(self.steps, mean) if score >= mean.max() - tolerance_db)

    def save(self, path: str | Path) -> None:
        """Write everything, including the raw samples, as JSON."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            "labels": self.labels, "steps": list(self.steps), "reference_steps": self.reference_steps,
            "axes": "arm, steps, moment, frame, seed",
            "truth_db": self.truth_db.tolist(), "self_db": self.self_db.tolist(),
        }))

    @classmethod
    def load(cls, path: str | Path) -> StudyResult:
        """Read a file written by :meth:`save`."""
        raw = json.loads(Path(path).read_text())
        return cls(raw["labels"], tuple(raw["steps"]), np.array(raw["truth_db"]), np.array(raw["self_db"]),
                   raw["reference_steps"])
