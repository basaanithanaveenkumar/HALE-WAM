"""Rendered simulator frame with exact depth and surface normals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimDepthFrame:
    """One rendered frame: ``rgb uint8 [S, S, 3]``, ``depth [S, S]`` metres, ``normal [S, S, 3]``."""

    robot: str
    rgb: np.ndarray
    depth: np.ndarray
    normal: np.ndarray
