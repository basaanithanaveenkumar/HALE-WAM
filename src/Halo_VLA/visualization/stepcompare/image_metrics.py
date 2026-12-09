"""How close two pictures are."""

from __future__ import annotations

import numpy as np


class ImageMetrics:
    """Picture comparisons on ``uint8`` arrays."""

    #: what two identical pictures score, instead of infinity
    MAX_DB = 99.0

    @classmethod
    def psnr(cls, a: np.ndarray, b: np.ndarray) -> float:
        """Peak signal-to-noise ratio in dB between two ``uint8`` pictures; higher is closer."""
        error = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
        if error == 0:
            return cls.MAX_DB
        return float(min(cls.MAX_DB, 10 * np.log10(255.0**2 / error)))
