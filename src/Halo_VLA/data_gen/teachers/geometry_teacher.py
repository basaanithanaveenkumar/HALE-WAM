"""The interface every depth-and-normal teacher implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class GeometryTeacher(ABC):
    """Labels RGB frames with metric depth and surface normals.

    Subclasses are registered in :data:`~Halo_VLA.data_gen.teachers.GEOMETRY_TEACHERS`, so a
    stronger teacher (for example MoGe-3 on a CUDA machine) is a new file, not a change here.
    """

    @abstractmethod
    def infer(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Label a batch of frames.

        Args:
            frames: ``uint8 [N, H, W, 3]`` RGB.

        Returns:
            ``(depth, normal, valid)``: metric depth ``float32 [N, H, W]`` in metres, unit
            normals ``float32 [N, H, W, 3]`` in camera coordinates, and a ``bool [N, H, W]``
            mask of pixels the teacher trusts (not sky, not at a depth edge).
        """
