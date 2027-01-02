"""Single main-process GeoCalib estimator with per-session calibration caching."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from loguru import logger

from Navik_VLA.core.device import empty_cache, resolve_device
from Navik_VLA.data.camera.camera_calibration import CameraCalibration
from Navik_VLA.data.camera.geocalib_estimator import GeoCalibEstimator


class SessionCalibrationCache:
    """Owns one :class:`GeoCalibEstimator` in the main process and caches results per session.

    Running GeoCalib once in the parent process avoids duplicating CUDA contexts and weights
    across every DataLoader worker (~566 MiB per worker) while guaranteeing each recording
    session is calibrated at most once.

    Args:
        weights: GeoCalib weight preset (``"pinhole"`` or ``"distorted"``).
        device: compute device (``None`` / ``"auto"`` resolves best available).
        img_mean: RGB normalization mean used by the dataset tensors.
        img_std: RGB normalization std used by the dataset tensors.
        img_size: output square image size for scaled intrinsics.
        estimator: optional pre-built estimator (for unit tests).
    """

    def __init__(
        self,
        *,
        weights: str = "pinhole",
        device: str | torch.device | None = None,
        img_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        img_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        img_size: int = 224,
        estimator: GeoCalibEstimator | None = None,
    ) -> None:
        self.device = resolve_device(device)
        self.weights = weights
        self.img_mean = tuple(float(v) for v in img_mean)
        self.img_std = tuple(float(v) for v in img_std)
        self.img_size = int(img_size)
        self._cache: dict[tuple[Any, ...], CameraCalibration] = {}
        if estimator is not None:
            self._estimator: GeoCalibEstimator | None = estimator
        else:
            GeoCalibEstimator.ensure_weights_cached(weights)
            self._estimator = GeoCalibEstimator(weights=weights, device=str(self.device))
        logger.info(
            "GeoCalib single-instance session cache initialized on {} (weights={})",
            self.device,
            weights,
        )

    @property
    def num_cached_sessions(self) -> int:
        """Number of unique recording sessions cached so far."""
        return len(self._cache)

    @property
    def is_released(self) -> bool:
        """Whether GeoCalib weights have been released from device memory."""
        return self._estimator is None

    def precalibrate_dataset(self, dataset: Any, *, release_after: bool = True) -> int:
        """Calibrate every unique session yielded by ``dataset.iter_session_frames()``.

        Args:
            dataset: dataset exposing ``iter_session_frames() -> (session_key, frames [N,3,H,W])``.
            release_after: free GeoCalib from VRAM immediately after precalibration finishes.

        Returns:
            Number of unique sessions cached.
        """
        iter_fn = getattr(dataset, "iter_session_frames", None)
        if iter_fn is None:
            return 0
        count = 0
        for session_key, frames in iter_fn():
            if session_key in self._cache:
                continue
            self.calibrate_session(session_key, frames)
            count += 1
            if count % 25 == 0:
                logger.info("GeoCalib precalibration progress: {} session(s) cached", count)
        if release_after:
            self.release()
            logger.info(
                "GeoCalib precalibration complete: {} session(s) cached; GPU model released (0 MB in VRAM during training)",
                count,
            )
        return count

    def _to_uint8_rgb(self, images: torch.Tensor) -> np.ndarray:
        """Convert normalized ``[N, 3, H, W]`` tensors on CPU/GPU to uint8 ``[N, H, W, 3]``."""
        mean = torch.tensor(self.img_mean, dtype=images.dtype, device=images.device).view(1, 3, 1, 1)
        std = torch.tensor(self.img_std, dtype=images.dtype, device=images.device).view(1, 3, 1, 1)
        rgb = (images * std + mean).clamp(0.0, 1.0)
        return (rgb * 255.0).round().byte().permute(0, 2, 3, 1).cpu().numpy()

    def calibrate_session(
        self, session_key: tuple[Any, ...], images: torch.Tensor
    ) -> CameraCalibration:
        """Return cached calibration for ``session_key``, computing it once on a miss."""
        cached = self._cache.get(session_key)
        if cached is not None:
            return cached
        if self._estimator is None:
            raise RuntimeError("SessionCalibrationCache estimator has already been released")
        calibration = self._estimator.estimate_session(
            self._to_uint8_rgb(images), self.img_size
        )
        self._cache[session_key] = calibration
        first = len(self._cache) == 1
        log = logger.info if first else logger.debug
        log(
            "GeoCalib calibrated session {} over {} frames (source={}, total_cached={})",
            session_key[0] if session_key else "unknown",
            images.size(0),
            calibration.source,
            len(self._cache),
        )
        return calibration

    def attach_to_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Attach ``intrinsics`` and ``cam_to_ego`` to ``batch`` using ``batch['session_key']``.

        Leaves batches that already carry ``intrinsics`` / ``cam_to_ego`` untouched.
        """
        if "intrinsics" in batch and "cam_to_ego" in batch:
            return batch
        session_keys = batch.get("session_key")
        images = batch.get("images")
        image_mask = batch.get("image_mask")
        if session_keys is None or images is None or not torch.is_tensor(images):
            return batch

        batch_size, max_n = images.shape[0], images.shape[1]
        padded_k = torch.eye(3).repeat(batch_size, max_n, 1, 1)  # [B, max_N, 3, 3]
        padded_pose = torch.eye(4).repeat(batch_size, max_n, 1, 1)  # [B, max_N, 4, 4]
        attached = False
        for i, raw_key in enumerate(session_keys):
            if raw_key is None:
                continue
            key = tuple(raw_key) if isinstance(raw_key, list) else raw_key
            n = int(image_mask[i].sum().item()) if image_mask is not None else max_n
            n = max(1, min(n, max_n))
            cal = self._cache.get(key)
            if cal is None:
                if self._estimator is None:
                    logger.debug(
                        "GeoCalib cache miss for session {} after model release; skipping calibration",
                        key[0] if key else "unknown",
                    )
                    continue
                cal = self.calibrate_session(key, images[i, :n])
            attached = True
            padded_k[i, :n] = cal.intrinsics.unsqueeze(0).expand(n, 3, 3)
            # Reuse cached per-frame poses when frame count matches, else repeat the first pose.
            if cal.cam_to_ego.size(0) == n:
                padded_pose[i, :n] = cal.cam_to_ego
            else:
                padded_pose[i, :n] = cal.cam_to_ego[0:1].expand(n, 4, 4)

        if attached:
            batch["intrinsics"] = padded_k
            batch["cam_to_ego"] = padded_pose
        return batch

    def release(self) -> None:
        """Free the GeoCalib model weights from GPU memory while keeping cached calibrations."""
        if self._estimator is not None:
            self._estimator = None
            empty_cache(self.device)
