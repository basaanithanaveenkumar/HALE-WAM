"""A local ``lerobot/droid_100`` clone (``dataset: droid``)."""

from __future__ import annotations

from typing import Literal

from Navik_VLA.core.config.sections.base import VLASection


class DroidConfig(VLASection):
    """A local ``lerobot/droid_100`` clone (``dataset: droid``)."""

    ARGS = {"data_root": "droid_data_root", "camera": "droid_camera", "normalize": "droid_normalize",
            "frame_cache_dir": "droid_frame_cache_dir", "geometry_cache_dir": "droid_geometry_cache_dir",
            "all_moments": "droid_all_moments", "geometry_teacher": "droid_geometry_teacher", "cameras": "droid_cameras",
            "geometry_tile_scale": "droid_geometry_tile_scale"}

    data_root: str | None = None
    camera: str = "observation.images.exterior_image_1_left"   # a key under videos/
    cameras: list[str] | None = None       # several cameras in one sample (first = primary); see docs/depth_action_consistency.md
    normalize: bool = False                # standardise actions and states per joint
    frame_cache_dir: str | None = None     # decode videos once into this folder
    geometry_cache_dir: str | None = None  # teacher depth/normal labels, generated when training starts
    geometry_teacher: Literal["da3", "moge2", "sim"] = "da3"   # da3: Apache-2.0; moge2: non-commercial; sim: exact simulator depth (hale-wam-sim-replay)
    geometry_tile_scale: int | None = None  # 2+: Depth-Pro-style zoomed tiles (about 15x slower)
    all_moments: bool = False              # include the first and last moments of each episode
