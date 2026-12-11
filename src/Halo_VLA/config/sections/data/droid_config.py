"""A local ``lerobot/droid_100`` clone (``dataset: droid``)."""

from __future__ import annotations

from typing import Literal

from Halo_VLA.config.sections.base import VLASection


class DroidConfig(VLASection):
    """A local ``lerobot/droid_100`` clone (``dataset: droid``)."""

    ARGS = {"data_root": "droid_data_root", "camera": "droid_camera", "normalize": "droid_normalize",
            "frame_cache_dir": "droid_frame_cache_dir", "geometry_cache_dir": "droid_geometry_cache_dir",
            "all_moments": "droid_all_moments", "geometry_teacher": "droid_geometry_teacher",
            "geometry_tile_scale": "droid_geometry_tile_scale"}

    data_root: str | None = None
    camera: Literal["observation.images.exterior_image_1_left", "observation.images.exterior_image_2_left",
                    "observation.images.wrist_image_left"] = "observation.images.exterior_image_1_left"
    normalize: bool = False                # standardise actions and states per joint
    frame_cache_dir: str | None = None     # decode videos once into this folder
    geometry_cache_dir: str | None = None  # teacher depth/normal labels, generated when training starts
    geometry_teacher: Literal["da3", "moge2"] = "da3"   # da3: Apache-2.0; moge2 weights are non-commercial
    geometry_tile_scale: int | None = None  # 2+: Depth-Pro-style zoomed tiles (about 15x slower)
    all_moments: bool = False              # include the first and last moments of each episode
