"""The arrays behaviour cloning trains on."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Demonstrations:
    """``images [N, H, W, 3]`` uint8, ``states [N, S]``, ``actions [N, A]``."""

    images: np.ndarray
    states: np.ndarray
    actions: np.ndarray

    def __len__(self) -> int:
        return len(self.actions)
