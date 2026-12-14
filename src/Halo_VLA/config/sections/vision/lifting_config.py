"""2D -> 3D / BEV lifting settings under ``model.vision.lifting``."""

from __future__ import annotations

from typing import Literal

from Halo_VLA.config.sections.base import VLASection


class LiftingConfig(VLASection):
    """Spatial feature lifting (``none`` disables lifting)."""

    OVERRIDES = {
        "type": "lifting_type",
        "out_channels": "lifting_out_channels",
        "lift_channels": "lifting_channels",
        "resolution": "lifting_resolution",
        "x_bounds": "lifting_x_bounds",
        "y_bounds": "lifting_y_bounds",
        "z_bounds": "lifting_z_bounds",
        "num_layers": "lifting_num_layers",
        "num_heads": "lifting_num_heads",
        "depth_bins": "lifting_depth_bins",
        "default_fov_deg": "lifting_default_fov_deg",
        "output_triplanes": "lifting_output_triplanes",
    }

    type: Literal[
        "none",
        "alpamayo",
        "bevformer",
        "depth_warp",
        "lift_splat",
        "mlp_view",
        "simple_bev",
        "tiim",
        "tpvformer",
    ] = "none"
    out_channels: int | None = None
    lift_channels: int = 128
    resolution: tuple[int, int, int] = (12, 12, 4)
    x_bounds: tuple[float, float] = (0.1, 1.3)
    y_bounds: tuple[float, float] = (-0.6, 0.6)
    z_bounds: tuple[float, float] = (-0.3, 0.7)
    num_layers: int = 2
    num_heads: int = 4
    depth_bins: int = 16
    default_fov_deg: float = 70.0
    output_triplanes: bool = True
