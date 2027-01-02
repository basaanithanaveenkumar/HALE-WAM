"""Depth Anything 3 (Apache-2.0) as the depth teacher, with normals derived from its depth."""

from __future__ import annotations

import numpy as np

from Navik_VLA.core.device import resolve_device
from Navik_VLA.data.generation.geometry.depth_normal_estimator import DepthNormalEstimator
from Navik_VLA.data.generation.geometry.edge_preserving_downsampler import EdgePreservingDownsampler
from Navik_VLA.data.generation.teachers import GEOMETRY_TEACHERS
from Navik_VLA.data.generation.teachers.da3_network import DA3Network
from Navik_VLA.data.generation.teachers.geometry_labels import GeometryLabels
from Navik_VLA.data.generation.teachers.geometry_teacher import GeometryTeacher

#: DA3's metric model predicts depth for a focal length of 300 pixels; real depth scales with focal
METRIC_FOCAL = 300.0


@GEOMETRY_TEACHERS.register_module(name="da3")
class DA3Teacher(GeometryTeacher):
    """Metric depth from DA3Metric-Large, the camera's focal length from DA3-Base, and normals
    from the depth.

    The metric model does not estimate the camera, and its depth only becomes metres once
    multiplied by ``focal / 300``; the any-view model estimates the focal length (within 14% of the
    simulator's true camera in our check). Both run at ``2x`` the frame size and are brought back
    with :class:`EdgePreservingDownsampler`, so object edges stay sharp. Normals come from the
    sharp depth through :class:`DepthNormalEstimator`, so depth and normals describe one surface.

    Args:
        depth_model: Hugging Face id of the depth network.
        camera_model: id of the network whose focal length is used; ``None`` uses a fixed
            ``fallback_focal`` (in image widths) instead.
        upscale: the networks run at ``upscale x`` the frame size (rounded to their patch of 14).
        batch_size: frames per forward pass.
        device: torch device; the best available one when ``None``.
        fallback_focal: focal length in image widths when there is no camera model.
    """

    def __init__(
        self,
        depth_model: str = "depth-anything/DA3METRIC-LARGE",
        camera_model: str | None = "depth-anything/DA3-BASE",
        upscale: int = 2,
        batch_size: int = 4,
        device: str | None = None,
        fallback_focal: float = 0.6,
    ) -> None:
        self.device = resolve_device(device)
        self.depth_net = DA3Network(depth_model, self.device)
        self.camera_net = None
        if camera_model is not None:
            self.camera_net = (
                self.depth_net
                if camera_model == depth_model
                else DA3Network(camera_model, self.device)
            )
        self.upscale, self.batch_size, self.fallback_focal = upscale, batch_size, fallback_focal
        self.metric = "METRIC" in depth_model.upper()
        self._normals = DepthNormalEstimator()

    def infer(self, frames: np.ndarray) -> GeometryLabels:
        parts = [
            self._infer(frames[s : s + self.batch_size])
            for s in range(0, len(frames), self.batch_size)
        ]
        return GeometryLabels(
            *(
                np.concatenate([getattr(p, k) for p in parts])
                for k in ("depth", "normal", "valid", "focal_px")
            )
        )

    def _infer(self, frames: np.ndarray) -> GeometryLabels:
        n, height, width, _ = frames.shape
        size = self.upscale * height
        if height != width or size % 14:
            raise ValueError(
                f"frames must be square with {self.upscale} x side divisible by 14, got {height}x{width}"
            )
        # 1. Focal length at the network's resolution.
        focal = np.full(n, self.fallback_focal * size, np.float64)
        if self.camera_net is not None:
            k = self.camera_net(frames, size)["intrinsics"].cpu().numpy()  # [n, 3, 3]
            focal = (k[:, 0, 0] + k[:, 1, 1]) / 2
        # 2. Depth, in metres for the metric model.
        out = self.depth_net(frames, size)
        depth = out["depth"].cpu().numpy().astype(np.float64)  # [n, size, size]
        if self.metric:
            depth = depth * (focal / METRIC_FOCAL)[:, None, None]
        valid = np.isfinite(depth) & (depth > 0)
        if "sky" in out:
            valid &= out["sky"].cpu().numpy() < 0.5
        # 3. Normals from the depth, then back to the frame size without blending edges.
        normal = self._normals.estimate(np.where(valid, depth, 1.0), focal)
        depth, normal, valid = EdgePreservingDownsampler(self.upscale).downsample(
            depth, normal, valid
        )
        return GeometryLabels(
            depth.astype(np.float32), normal, valid, (focal / self.upscale).astype(np.float32)
        )
