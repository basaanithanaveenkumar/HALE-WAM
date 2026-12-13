"""Shrink a depth map by an integer factor without inventing depths that exist nowhere."""

from __future__ import annotations

import numpy as np


class EdgePreservingDownsampler:
    """Each ``factor x factor`` block becomes one of its own pixels: the trusted pixel whose
    log-depth is closest to the block's median.

    Averaging a block that straddles an edge gives a depth between foreground and background,
    a "flying pixel" that belongs to no surface; on an edge the median pick keeps one side
    instead, so edges stay one pixel sharp. The normal and the validity of the picked pixel come
    along, so depth and normals stay consistent.
    """

    def __init__(self, factor: int) -> None:
        if factor < 1:
            raise ValueError(f"factor must be at least 1, got {factor}")
        self.factor = factor

    def downsample(
        self, depth: np.ndarray, normal: np.ndarray, valid: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``depth [N, H, W]``, ``normal [N, H, W, 3]``, ``valid [N, H, W]`` with ``H`` and ``W``
        divisible by the factor -> the same at ``H / factor``, ``W / factor``."""
        k = self.factor
        if k == 1:
            return depth, normal, valid
        n, h, w = depth.shape
        if h % k or w % k:
            raise ValueError(f"size {h}x{w} is not divisible by {k}")

        # 1. Blocks as a last axis: [N, h, w, k*k, ...].
        def blocks(a: np.ndarray) -> np.ndarray:
            tiled = a.reshape(n, h // k, k, w // k, k, *a.shape[3:]).swapaxes(2, 3)
            return tiled.reshape(n, h // k, w // k, k * k, *a.shape[3:])

        log_depth = np.log(np.clip(blocks(depth), 1e-6, None))
        trusted = blocks(valid)
        # 2. Median of the trusted pixels, then the pixel nearest to it.
        median = np.nanmedian(np.where(trusted, log_depth, np.nan), axis=-1, keepdims=True)
        distance = np.where(trusted, np.abs(log_depth - np.nan_to_num(median)), np.inf)
        pick = np.argmin(distance, axis=-1)[..., None]  # [N, h, w, 1]

        def take(a: np.ndarray) -> np.ndarray:
            index = pick if a.ndim == 4 else pick[..., None]
            return np.take_along_axis(a, index, axis=3)[:, :, :, 0]

        return take(blocks(depth)), take(blocks(normal)), take(trusted)
