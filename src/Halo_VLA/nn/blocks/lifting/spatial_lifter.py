"""Bridge between HALE-WAM vision encoders and Halos-lift 2D -> 3D / BEV lifters."""

from __future__ import annotations

import torch
import torch.nn as nn
from lifting.geometry import Cameras, DepthBins, GridSpec
from lifting.lifters import LIFTERS

from .canonical_camera_rig import CanonicalCameraRig
from .lifting_metrics import LiftingMetrics
from .lifting_output import LiftingOutput

#: Supported lifter names in HALE-WAM (``"none"`` disables lifting).
LIFTING_TECHNIQUES: tuple[str, ...] = ("none", *LIFTERS.names())


class SpatialLifter(nn.Module):
    """Wrap any ``Halos-lift`` 2D -> BEV/3D lifter as a drop-in HALE-WAM spatial module."""

    def __init__(
        self,
        lifting_type: str,
        in_channels: int,
        out_channels: int | None = None,
        *,
        image_size: tuple[int, int] = (224, 224),
        feature_size: tuple[int, int] = (14, 14),
        num_cameras: int = 1,
        lift_channels: int = 128,
        x_bounds: tuple[float, float] = (0.1, 1.3),
        y_bounds: tuple[float, float] = (-0.6, 0.6),
        z_bounds: tuple[float, float] = (-0.3, 0.7),
        resolution: tuple[int, int, int] = (12, 12, 4),
        num_layers: int = 2,
        num_heads: int = 4,
        depth_bins: int | None = None,
        default_fov_deg: float = 70.0,
        output_triplanes: bool = False,
    ) -> None:
        super().__init__()
        if lifting_type not in LIFTERS:
            raise ValueError(
                f"unknown lifting technique {lifting_type!r}; available: {LIFTING_TECHNIQUES}"
            )
        self.lifting_type = lifting_type
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels
        self.image_size = image_size
        self.feature_size = feature_size
        self.num_cameras = num_cameras
        self.default_fov_deg = default_fov_deg

        # Ensure internal channel width is divisible by attention heads.
        inner = max(num_heads, (lift_channels // num_heads) * num_heads)
        self.in_proj = (
            nn.Conv2d(in_channels, inner, kernel_size=1)
            if in_channels != inner
            else nn.Identity()
        )
        self.out_proj = (
            nn.Conv2d(inner, self.out_channels, kernel_size=1)
            if inner != self.out_channels
            else nn.Identity()
        )
        self.norm = nn.LayerNorm(self.out_channels)

        self.grid = GridSpec(
            x_bounds=tuple(x_bounds),
            y_bounds=tuple(y_bounds),
            z_bounds=tuple(z_bounds),
            resolution=tuple(resolution),
        )
        kwargs: dict = {"grid": self.grid, "in_channels": inner, "out_channels": inner}
        if lifting_type in {"tiim", "depth_warp", "lift_splat"} and depth_bins is None:
            raise ValueError(
                f"lifting_type {lifting_type!r} discretizes depth rays and needs model.lifter.depth_bins"
            )
        if lifting_type in {"bevformer", "tpvformer", "alpamayo"}:
            kwargs.update({"num_layers": num_layers, "num_heads": num_heads, "num_levels": 1})
        elif lifting_type == "tiim":
            kwargs.update(
                {
                    "num_layers": max(1, num_layers),
                    "num_heads": num_heads,
                    "depth_bins": DepthBins(x_bounds[0], x_bounds[1], depth_bins),
                }
            )
        elif lifting_type in {"depth_warp", "lift_splat"}:
            kwargs.update({"depth_bins": DepthBins(x_bounds[0], x_bounds[1], depth_bins)})
        elif lifting_type == "mlp_view":
            kwargs.update({"feature_size": feature_size, "num_cameras": num_cameras})

        self.lifter = LIFTERS.build(lifting_type, **kwargs)
        self.triplane_mode = bool(output_triplanes and hasattr(self.lifter, "lift_planes"))
        k_default, pose_default = self._canonical_rig(num_cameras, image_size, default_fov_deg)
        self.register_buffer("_default_intrinsics", k_default, persistent=False)
        self.register_buffer("_default_cam_to_ego", pose_default, persistent=False)

    @property
    def num_tokens(self) -> int:
        if self.triplane_mode:
            nx, ny, nz = self.grid.resolution
            return nx * ny + nx * nz + ny * nz
        return self.grid.num_cells_bev

    @staticmethod
    def _canonical_rig(
        num_cameras: int, image_size: tuple[int, int], fov_deg: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Default robotics pinhole rig looking forward/downward across the workspace grid."""
        return CanonicalCameraRig.build(num_cameras, image_size, fov_deg)

    def _build_cameras(
        self,
        batch_size: int,
        num_cameras: int,
        device: torch.device,
        dtype: torch.dtype,
        intrinsics: torch.Tensor | None,
        cam_to_ego: torch.Tensor | None,
    ) -> Cameras:
        """Resolve ``Cameras`` preferring measured geometry over the canonical rig."""
        return CanonicalCameraRig.resolve(
            batch_size=batch_size,
            num_cameras=num_cameras,
            image_size=self.image_size,
            fov_deg=self.default_fov_deg,
            default_intrinsics=self._default_intrinsics,
            default_cam_to_ego=self._default_cam_to_ego,
            device=device,
            dtype=dtype,
            intrinsics=intrinsics,
            cam_to_ego=cam_to_ego,
        )

    def forward(
        self,
        spatial_features: torch.Tensor,
        *,
        intrinsics: torch.Tensor | None = None,
        cam_to_ego: torch.Tensor | None = None,
    ) -> LiftingOutput:
        """Lift 2D camera feature maps into 3D/BEV tokens.

        Args:
            spatial_features: ``[B, N_cam, C_in, H_f, W_f]`` (or ``[B, C_in, H_f, W_f]``).
            intrinsics: optional measured pinhole matrices ``[B, N_cam, 3, 3]`` in input-image pixels.
            cam_to_ego: optional measured camera-to-ego poses ``[B, N_cam, 4, 4]``.

        Returns:
            :class:`LiftingOutput` with ``tokens [B, X*Y, out_channels]``,
            ``bev_map [B, out_channels, X, Y]``, and detached TensorBoard metrics.
        """
        if spatial_features.dim() == 4:
            spatial_features = spatial_features.unsqueeze(1)  # [B, 1, C_in, H_f, W_f]
        b, n_cam, c_in, h_f, w_f = spatial_features.shape

        # 1. Project channels into lifter dimension.
        flat = spatial_features.reshape(b * n_cam, c_in, h_f, w_f)  # [B*N, C_in, H_f, W_f]
        projected = self.in_proj(flat).view(b, n_cam, -1, h_f, w_f)  # [B, N, C_inner, H_f, W_f]

        # 2. Sanitize projected features and lift 2D -> 3D (tri-planes or BEV).
        projected = torch.nan_to_num(projected, nan=0.0, posinf=0.0, neginf=0.0)
        cameras = self._build_cameras(
            b, n_cam, projected.device, projected.dtype, intrinsics, cam_to_ego
        )
        if self.triplane_mode:
            tpv = self.lifter.lift_planes([projected], cameras)
            out_planes = {
                "xy": self.out_proj(tpv.xy),
                "xz": self.out_proj(tpv.xz),
                "yz": self.out_proj(tpv.yz),
            }
            plane_tokens = {
                name: self.norm(plane.flatten(2).transpose(1, 2))
                for name, plane in out_planes.items()
            }
            tokens = torch.cat([plane_tokens["xy"], plane_tokens["xz"], plane_tokens["yz"]], dim=1)
            metrics = LiftingMetrics.compute_triplanes(spatial_features, out_planes)
            return LiftingOutput(
                tokens=tokens,
                bev_map=out_planes["xy"],
                metrics=metrics,
                planes=out_planes,
                plane_tokens=plane_tokens,
            )

        bev_inner = self.lifter([projected], cameras)  # [B, C_inner, X, Y]

        # 3. Project to out_channels and normalize tokens.
        bev_out = self.out_proj(bev_inner)  # [B, out_channels, X, Y]
        tokens = self.norm(bev_out.flatten(2).transpose(1, 2))  # [B, X*Y, out_channels]

        # 4. Compute TensorBoard feature diagnostics.
        metrics = LiftingMetrics.compute(spatial_features, bev_out)
        return LiftingOutput(tokens=tokens, bev_map=bev_out, metrics=metrics)
