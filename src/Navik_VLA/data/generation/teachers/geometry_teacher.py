"""The interface every depth-and-normal teacher implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from Navik_VLA.data.generation.teachers.geometry_labels import GeometryLabels


class GeometryTeacher(ABC):
    """Labels RGB frames with metric depth, surface normals and the camera's focal length.

    Subclasses are registered in :data:`~Navik_VLA.data.generation.teachers.GEOMETRY_TEACHERS`, so a
    stronger teacher is a new file, not a change here.
    """

    @abstractmethod
    def infer(self, frames: np.ndarray) -> GeometryLabels:
        """Label ``uint8 [N, H, W, 3]`` RGB frames; see :class:`GeometryLabels`."""
