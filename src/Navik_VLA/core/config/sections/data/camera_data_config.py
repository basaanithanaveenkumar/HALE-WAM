"""``data.camera``: where the lifter's camera intrinsics and poses come from."""

from __future__ import annotations

from typing import Literal

from Navik_VLA.core.config.sections.base import VLASection


class CameraDataConfig(VLASection):
    """Measured camera geometry handed to the spatial lifter with every image.

    ``auto`` uses the best measurement each dataset can give: the exact simulator camera for
    ``simulation_bc``, GeoCalib (focal length + gravity) for real video (``egocentric``,
    ``hf_stream``). ``none`` keeps the lifter's last-resort ``model.lifter.default_fov_deg`` rig.
    """

    ARGS = {"source": "camera_source", "geocalib_weights": "geocalib_weights"}

    #: auto | none
    source: Literal["auto", "none"] = "auto"
    #: GeoCalib weights for real video: pinhole | distorted
    geocalib_weights: Literal["pinhole", "distorted"] = "pinhole"
