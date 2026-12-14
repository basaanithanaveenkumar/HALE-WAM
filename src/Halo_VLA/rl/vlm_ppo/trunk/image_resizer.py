"""Shrinks camera frames to the trunk's input size."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image


class ImageResizer:
    """``N`` frames ``[H, W, 3]`` -> ``[N, size, size, 3]`` uint8."""

    def __init__(self, size: int) -> None:
        self.size = size

    def __call__(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        shape = (self.size, self.size)
        return np.stack(
            [np.asarray(Image.fromarray(f).resize(shape, Image.BILINEAR)) for f in frames]
        )
