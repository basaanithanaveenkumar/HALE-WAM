"""Surface normals from a depth map, without smearing them across object edges."""

from __future__ import annotations

import numpy as np


class DepthNormalEstimator:
    """Back-project every pixel with a pinhole camera, then take the cross product of the two
    neighbouring surface directions.

    The usual central difference blends the two sides of a depth edge, so a cup's rim gets a
    normal halfway between the cup and the table behind it: a blurred band of wrong normals.
    Here each pixel takes, per image axis, whichever one-sided difference (left or right, up or
    down) has the smaller depth change, so the normal comes from the surface the pixel is on
    (the same idea as the edge-aware stencils in Depth Pro and in shape-from-depth work).

    A bilateral plane fit over 3x3 to 9x9 same-surface neighbours was tried instead and was not
    better on simulator frames with exact depth (DA3 normals 21.0 deg with differences, 22.4 to
    23.5 deg with plane fits): the error of depth-derived normals comes from the depth's shape,
    not from pixel noise.

    Normals use camera coordinates (x right, y down, z forward) and point towards the camera,
    like the teachers' own normals.
    """

    def estimate(self, depth: np.ndarray, focal_px: np.ndarray) -> np.ndarray:
        """``depth [N, H, W]`` (metres) and ``focal_px [N]`` -> unit normals ``[N, H, W, 3]``."""
        depth = np.asarray(depth, np.float64)
        n, h, w = depth.shape
        points = self._points(depth, np.asarray(focal_px, np.float64))  # [N, H, W, 3]
        along_x = self._one_sided(points, depth, axis=2)  # [N, H, W, 3]
        along_y = self._one_sided(points, depth, axis=1)  # [N, H, W, 3]
        normal = np.cross(along_y, along_x)  # points towards the camera for a front-facing surface
        # 1. Orient every normal towards the camera (n . p < 0).
        flip = (normal * points).sum(-1, keepdims=True) > 0
        normal = np.where(flip, -normal, normal)
        length = np.linalg.norm(normal, axis=-1, keepdims=True)
        return (normal / np.maximum(length, 1e-12)).astype(np.float32)

    @staticmethod
    def _points(depth: np.ndarray, focal_px: np.ndarray) -> np.ndarray:
        n, h, w = depth.shape
        v, u = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")  # pixel centres
        f = focal_px[:, None, None]
        x = (u[None] - w / 2) / f * depth
        y = (v[None] - h / 2) / f * depth
        return np.stack([x, y, depth], axis=-1)

    @staticmethod
    def _one_sided(points: np.ndarray, depth: np.ndarray, axis: int) -> np.ndarray:
        """Per pixel, the forward or backward difference along ``axis``, whichever crosses the
        smaller depth change; image borders use the only side they have."""
        forward = np.diff(points, axis=axis, append=np.take(points, [-1], axis=axis))
        backward = np.diff(points, axis=axis, prepend=np.take(points, [0], axis=axis))
        jump_forward = np.abs(np.diff(depth, axis=axis, append=np.take(depth, [-1], axis=axis)))
        jump_backward = np.abs(np.diff(depth, axis=axis, prepend=np.take(depth, [0], axis=axis)))
        last = [slice(None)] * 3
        last[axis] = -1
        jump_forward[tuple(last)] = np.inf  # no forward neighbour on the last row/column
        first = [slice(None)] * 3
        first[axis] = 0
        jump_backward[tuple(first)] = np.inf
        use_forward = (jump_forward <= jump_backward)[..., None]
        return np.where(use_forward, forward, backward)
