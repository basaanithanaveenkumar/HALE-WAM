"""``model.lifter``: single choice of 2D -> 3D / BEV spatial feature lifting."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from Halo_VLA.config.sections.base import VLASection

_GEOMETRY_FIELDS: frozenset[str] = frozenset({
    "out_channels",
    "lift_channels",
    "resolution",
    "x_bounds",
    "y_bounds",
    "z_bounds",
    "num_layers",
    "num_heads",
    "depth_bins",
    "default_fov_deg",
    "output_triplanes",
    "share_image_features",
})


class LiftingConfig(VLASection):
    """Spatial feature lifting (``none`` disables lifting)."""

    OVERRIDES = {
        "choice": "lifting_type",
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
        "share_image_features": "lifting_share_image_features",
    }

    #: lifter method: none | tpvformer | bevformer | depth_warp | lift_splat | simple_bev | mlp_view | tiim | alpamayo
    choice: Literal[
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
    #: output channels passed to projector (null = match vision channels)
    out_channels: int | None = Field(None, gt=0)
    #: internal 3D lifting channel width
    lift_channels: int = Field(128, gt=0)
    #: voxel grid [X, Y, Z]
    resolution: tuple[int, int, int] = (12, 12, 4)
    #: ego X/Y/Z metric bounds in metres [min, max]
    x_bounds: tuple[float, float] = (0.1, 1.3)
    y_bounds: tuple[float, float] = (-0.6, 0.6)
    z_bounds: tuple[float, float] = (-0.3, 0.7)
    #: attention layers / heads inside 3D lifter
    num_layers: int = Field(2, gt=0)
    num_heads: int = Field(4, gt=0)
    #: discretized depth bins for frustum lifters
    depth_bins: int = Field(16, gt=0)
    #: camera horizontal field of view in degrees
    default_fov_deg: float = Field(70.0, gt=0)
    #: project 3D volume into 3 orthogonal tri-planes (xy, xz, yz)
    output_triplanes: bool = True
    #: true also projects raw 2D image encoder tokens and appends them alongside the lifted tokens
    share_image_features: bool = False

    @model_validator(mode="after")
    def _validate_choice(self) -> LiftingConfig:
        allowed = set() if self.choice == "none" else _GEOMETRY_FIELDS
        self._require_allowed_fields("model.lifter", self.choice, allowed)
        return self
