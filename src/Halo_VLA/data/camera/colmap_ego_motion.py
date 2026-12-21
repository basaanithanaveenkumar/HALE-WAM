"""Relative camera motion between two frames with COLMAP (pycolmap, BSD-3-Clause)."""

from __future__ import annotations

import numpy as np
import torch
from hale_core.exceptions import MissingDependencyError

_INSTALL_HINT = (
    "pycolmap is not installed: uv pip install pycolmap  (COLMAP is BSD-3-Clause; source in ext_pkgs/colmap)"
)


class ColmapEgoMotion:
    """Estimates how the camera moved between two RGB frames: SIFT, matching, robust two-view geometry.

    A single moving camera fixes translation only up to scale, so the translation is returned as a
    unit direction and the rotation in metres-free radians. Callers that need metres must supply
    a depth scale; nothing here invents one.

    Args:
        max_features: SIFT keypoints kept per frame.
        ratio: Lowe ratio-test threshold for descriptor matching.
        min_matches: fewer verified matches than this give no pose.
    """

    def __init__(self, max_features: int = 2000, ratio: float = 0.8, min_matches: int = 30) -> None:
        try:
            import pycolmap
        except ImportError as exc:
            raise MissingDependencyError("pycolmap", _INSTALL_HINT) from exc
        self._pycolmap = pycolmap
        self.max_features, self.ratio, self.min_matches = max_features, ratio, min_matches
        self.sift = pycolmap.Sift()

    def relative_pose(self, frame_a: np.ndarray, frame_b: np.ndarray, intrinsics: np.ndarray) -> np.ndarray | None:
        """``(t_dir[3], rotvec[3])`` taking camera A to camera B, or ``None`` when the views do not match.

        Args:
            frame_a, frame_b: ``uint8 [H, W, 3]`` frames of one camera.
            intrinsics: ``[3, 3]`` pinhole matrix in these frames' pixels.
        """
        # 1. SIFT keypoints and descriptors.
        kp_a, desc_a = self._features(frame_a)
        kp_b, desc_b = self._features(frame_b)
        if len(kp_a) < self.min_matches or len(kp_b) < self.min_matches:
            return None
        # 2. Ratio-test matching in descriptor space.
        pairs = self._match(desc_a, desc_b)
        if len(pairs) < self.min_matches:
            return None
        # 3. Robust relative pose from the matched points.
        height, width = frame_a.shape[:2]
        camera = self._pycolmap.Camera.create_from_model_name(
            1, "PINHOLE", float(intrinsics[0, 0]), width, height
        )
        camera.params = [float(intrinsics[0, 0]), float(intrinsics[1, 1]), float(intrinsics[0, 2]), float(intrinsics[1, 2])]
        pts_a = kp_a[pairs[:, 0], :2].astype(np.float64)  # [M, 2]
        pts_b = kp_b[pairs[:, 1], :2].astype(np.float64)  # [M, 2]
        result = self._pycolmap.estimate_relative_pose(camera, pts_a, camera, pts_b)
        if result is None:
            return None
        import cv2

        pose = result["cam2_from_cam1"]
        rotvec, _ = cv2.Rodrigues(np.asarray(pose.rotation.matrix(), dtype=np.float64))
        translation = np.asarray(pose.translation, dtype=np.float64)
        direction = translation / max(float(np.linalg.norm(translation)), 1e-9)
        return np.concatenate([direction, rotvec.reshape(3)]).astype(np.float32)

    def _features(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import cv2

        gray = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0)
        keypoints, descriptors = self.sift.extract(gray)
        if len(keypoints) > self.max_features:
            keypoints, descriptors = keypoints[: self.max_features], descriptors[: self.max_features]
        return keypoints, descriptors

    def _match(self, desc_a: np.ndarray, desc_b: np.ndarray) -> np.ndarray:
        """``[M, 2]`` index pairs that pass the ratio test and are mutual nearest neighbours."""
        a = torch.from_numpy(desc_a.astype(np.float32))
        b = torch.from_numpy(desc_b.astype(np.float32))
        dist = torch.cdist(a, b)  # [Na, Nb]
        best2 = dist.topk(2, dim=1, largest=False)  # values [Na, 2]
        passes = best2.values[:, 0] < self.ratio * best2.values[:, 1]
        forward = best2.indices[:, 0]  # [Na]
        backward = dist.argmin(dim=0)  # [Nb]
        mutual = backward[forward] == torch.arange(len(a))
        keep = passes & mutual
        return torch.stack([torch.nonzero(keep).squeeze(1), forward[keep]], dim=1).numpy()
