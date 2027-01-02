"""Boundary F1: do the edges in a depth or normal map sit where the true edges are?"""

from __future__ import annotations

import numpy as np

#: Depth Pro's thresholds: an edge where one neighbour is 5% to 25% farther than the other
DEPTH_RATIOS = np.linspace(1.05, 1.25, 10)
#: our analogue for normals: an edge where neighbouring normals differ by 15 to 45 degrees
NORMAL_ANGLES = np.linspace(15.0, 45.0, 10)


class BoundaryF1:
    """The boundary metric of Depth Pro (Bochkovskii et al., 2024), and its analogue for normals.

    For each pair of horizontally or vertically neighbouring pixels, an edge is present when
    their depths differ by more than a ratio ``t`` (or their normals by more than an angle).
    Precision is the share of predicted edges that are true edges, recall the share of true edges
    that are predicted, and F1 their harmonic mean; the score is the mean F1 over the thresholds.
    Edges must match pixel for pixel, so a boundary one pixel off counts as missed: blurred
    edges score low even when the average depth error is small.
    """

    @classmethod
    def depth(cls, predicted: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> float:
        """``[H, W]`` depths (any common scale) and a trusted-pixel mask -> F1 in [0, 1]."""
        pairs = [cls._pairs(np.log(np.clip(d, 1e-6, None))) for d in (predicted, truth)]
        trusted = cls._pairs_mask(valid)
        scores = [
            cls._f1(p > np.log(t), g > np.log(t), trusted)
            for t in DEPTH_RATIOS
            for p, g in [(pairs[0], pairs[1])]
        ]
        return float(np.nanmean(scores))

    @classmethod
    def normal(cls, predicted: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> float:
        """``[H, W, 3]`` unit normals and a mask -> F1 in [0, 1]."""
        angles = [cls._angle_pairs(n) for n in (predicted, truth)]
        trusted = cls._pairs_mask(valid)
        return float(
            np.nanmean([cls._f1(angles[0] > a, angles[1] > a, trusted) for a in NORMAL_ANGLES])
        )

    @staticmethod
    def _pairs(values: np.ndarray) -> np.ndarray:
        """Absolute differences of right and down neighbours, flattened together."""
        return np.concatenate(
            [np.abs(np.diff(values, axis=1)).ravel(), np.abs(np.diff(values, axis=0)).ravel()]
        )

    @staticmethod
    def _angle_pairs(normal: np.ndarray) -> np.ndarray:
        cosine = lambda a, b: np.clip((a * b).sum(-1), -1, 1)  # noqa: E731
        right = cosine(normal[:, 1:], normal[:, :-1]).ravel()
        down = cosine(normal[1:], normal[:-1]).ravel()
        return np.degrees(np.arccos(np.concatenate([right, down])))

    @staticmethod
    def _pairs_mask(valid: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [(valid[:, 1:] & valid[:, :-1]).ravel(), (valid[1:] & valid[:-1]).ravel()]
        )

    @staticmethod
    def _f1(predicted: np.ndarray, truth: np.ndarray, trusted: np.ndarray) -> float:
        predicted, truth = predicted & trusted, truth & trusted
        if not truth.any():
            return np.nan  # no true edge at this threshold: nothing to find
        hits = (predicted & truth).sum()
        precision = hits / max(predicted.sum(), 1)
        recall = hits / truth.sum()
        return 0.0 if hits == 0 else float(2 * precision * recall / (precision + recall))
