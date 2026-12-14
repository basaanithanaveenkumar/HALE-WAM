"""Rank correlation and ranking accuracy metrics for a VLM reward judge."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FidelityResult:
    """Rank correlation and ranking accuracy of the judge against the simulator."""

    spearman: float
    auc: float
    lifts: np.ndarray
    scores: np.ndarray

    def __str__(self) -> str:
        return (
            f"Spearman {self.spearman:.3f} | AUC (bar up by 5 cm or not) {self.auc:.3f} | "
            f"score range {self.scores.min():.3f}-{self.scores.max():.3f} | {len(self.scores)} frames"
        )
