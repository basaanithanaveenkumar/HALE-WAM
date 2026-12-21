"""What a geometry teacher returns for a batch of frames."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GeometryLabels:
    """Per-pixel labels, aligned with the input frames.

    Args:
        depth: metric depth ``float32 [N, H, W]`` in metres.
        normal: unit normals ``float32 [N, H, W, 3]``, camera coordinates (x right, y down,
            z forward), pointing towards the camera.
        valid: ``bool [N, H, W]``, pixels the teacher trusts.
        focal_px: focal length of each frame in pixels ``float32 [N]`` (the teacher's estimate);
            needed to turn depth into 3-D points and normals.
    """

    depth: np.ndarray
    normal: np.ndarray
    valid: np.ndarray
    focal_px: np.ndarray

    def __post_init__(self) -> None:
        n, h, w = self.depth.shape
        if (
            self.normal.shape != (n, h, w, 3)
            or self.valid.shape != (n, h, w)
            or self.focal_px.shape != (n,)
        ):
            raise ValueError(
                f"inconsistent label shapes: depth {self.depth.shape}, normal {self.normal.shape}, "
                f"valid {self.valid.shape}, focal {self.focal_px.shape}"
            )
