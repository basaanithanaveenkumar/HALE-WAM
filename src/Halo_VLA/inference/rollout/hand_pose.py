"""Where a hand is, in words a person can check against a picture."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HandPose:
    """Args:
    name: ``left`` or ``right``.
    position: gripper centre in world metres ``[x, y, z]``.
    opening: gripper, 0 = closed, 1 = fully open.
    """

    name: str
    position: np.ndarray
    opening: float
