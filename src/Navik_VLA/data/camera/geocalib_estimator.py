"""Camera intrinsics and gravity from single RGB frames with GeoCalib (cvg/GeoCalib)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch
from hale_core.exceptions import MissingDependencyError
from loguru import logger

from Navik_VLA.core.device import resolve_device
from Navik_VLA.data.camera.camera_calibration import CameraCalibration
from Navik_VLA.data.camera.gravity_aligned_frame import GravityAlignedFrame

_INSTALL_HINT = (
    "GeoCalib is a submodule: git submodule update --init ext_pkgs/GeoCalib && "
    "uv pip install --no-deps -e ext_pkgs/GeoCalib  (code Apache-2.0, weights CC BY 4.0)"
)


def _load_geocalib():
    """Import GeoCalib, shimming ``torch.jit.script`` on PyTorch builds that removed it."""
    added_shim = not hasattr(torch.jit, "script")
    if added_shim:
        # Upstream cvg/GeoCalib decorates helpers in misc.py with @torch.jit.script at import time.
        torch.jit.script = lambda fn, *args, **kwargs: fn
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r".*torch\.jit\.script.*", category=FutureWarning
            )
            from geocalib import GeoCalib

        return GeoCalib
    finally:
        if added_shim and hasattr(torch.jit, "script"):
            delattr(torch.jit, "script")


class GeoCalibEstimator:
    """Estimates the lens and the gravity direction of a clip, so lifters need no guessed field of view.

    GeoCalib predicts the focal length and the up direction of a frame. A recording session is shot
    with one fixed lens, so one focal length is estimated per session from its frames, while the
    up direction (gravity) is kept per frame because a hand-held camera tilts as it moves.

    Args:
        weights: ``"pinhole"`` or ``"distorted"`` GeoCalib weights.
        device: torch device; the best available one when ``None``.
        model: an already built GeoCalib-like object (tests); loaded from the package when ``None``.
    """

    _WEIGHT_URLS = {
        "pinhole": "https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar",
        "distorted": "https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-distorted.tar",
    }

    @classmethod
    def ensure_weights_cached(cls, weights: str = "pinhole") -> None:
        """Download GeoCalib weights once in the parent process so workers do not race."""
        url = cls._WEIGHT_URLS.get(weights)
        if url is None:
            return
        model_dir = Path(torch.hub.get_dir()) / "geocalib"
        cached = model_dir / f"{weights}.tar"
        if cached.is_file():
            return
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(cached), progress=True)

    def __init__(self, weights: str = "pinhole", device: str | None = None, model=None) -> None:
        self.device = resolve_device(device)
        loaded_from_pkg = model is None
        if loaded_from_pkg:
            try:
                GeoCalib = _load_geocalib()
            except ImportError as exc:
                raise MissingDependencyError("geocalib", _INSTALL_HINT) from exc
            model = GeoCalib(weights=weights)
        try:
            self.model = model.to(self.device)
        except RuntimeError as exc:
            if self.device.type == "cuda" and "forked subprocess" in str(exc):
                logger.warning(
                    "CUDA cannot be re-initialized in a forked subprocess; falling back to CPU for GeoCalib"
                )
                self.device = torch.device("cpu")
                self.model = model.to(self.device)
            else:
                raise
        if loaded_from_pkg:
            logger.info("loaded GeoCalib ({}) on {}", weights, self.device)

    @torch.no_grad()
    def estimate_session(self, frames: np.ndarray, out_size: int) -> CameraCalibration:
        """``frames uint8 [N, H, W, 3]`` from one recording session -> one calibration.

        The lens is fixed for a session (one camera), so the focal length is the median over the
        frames. Gravity stays per frame (``cam_to_ego`` has one row per input frame) because the
        camera tilts within a recording.
        """
        if frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError(f"frames must be [N, H, W, 3], got {frames.shape}")
        height, width = frames.shape[1:3]
        focals, ups = [], []
        for frame in frames:
            # 1. One frame at a time: GeoCalib resizes each to its own working size.
            image = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1).float() / 255.0  # [3, H, W]
            result = self.model.calibrate(image.to(self.device))
            # 2. Focal length in pixels of the original frame, and up in camera coordinates.
            focals.append(result["camera"].f[0].float().cpu())  # [2]
            ups.append(result["gravity"].vec3d[0].float().cpu())  # [3]
        # 3. One lens per session: median focal, principal point at the image centre.
        focal = torch.stack(focals).median(dim=0).values  # [2] (fx, fy)
        intrinsics = torch.tensor(
            [[focal[0] * out_size / width, 0.0, out_size / 2.0],
             [0.0, focal[1] * out_size / height, out_size / 2.0],
             [0.0, 0.0, 1.0]]
        )  # [3, 3]
        cam_to_ego = GravityAlignedFrame.cam_to_ego(torch.stack(ups))  # [N, 4, 4]
        return CameraCalibration(intrinsics=intrinsics, cam_to_ego=cam_to_ego, source="geocalib")
