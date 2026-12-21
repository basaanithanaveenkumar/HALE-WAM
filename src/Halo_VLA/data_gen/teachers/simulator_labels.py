"""Exact depth from the simulator, written by ``hale-wam-sim-replay`` rather than inferred."""

from __future__ import annotations

import numpy as np

from Halo_VLA.data_gen.teachers import GEOMETRY_TEACHERS
from Halo_VLA.data_gen.teachers.geometry_labels import GeometryLabels
from Halo_VLA.data_gen.teachers.geometry_teacher import GeometryTeacher
from Halo_VLA.core.exceptions import HaloVLAConfigError


@GEOMETRY_TEACHERS.register_module(name="sim")
class SimulatorLabels(GeometryTeacher):
    """``geometry_teacher: sim`` reads the renderer's depth that the replay stored next to the
    videos. It has nothing to infer from pictures, so a missing label is an error, not a job."""

    def infer(self, frames: np.ndarray) -> GeometryLabels:
        raise HaloVLAConfigError(
            "no simulator depth for this video: run hale-wam-sim-replay on the dataset first, and "
            "point data.droid.geometry_cache_dir at its geometry/ folder"
        )
