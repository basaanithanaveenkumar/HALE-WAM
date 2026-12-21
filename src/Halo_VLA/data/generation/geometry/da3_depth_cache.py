"""Disk-backed offline DA3-SMALL depth, normal, and depth-residual cache.

Mirrors :class:`~Halo_VLA.nn.models.visual_prediction.dino_target_cache.DinoTargetCache`:
runs once offline before training starts, writes ``fp16`` geometry tensors atomically to disk,
and releases the depth teacher so it uses **0 MB VRAM** during training.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger

from Halo_VLA.data.generation.geometry.da3_depth_estimator import DA3DepthEstimator
from Halo_VLA.data.generation.geometry.depth_normal_estimator import DepthNormalEstimator
from Halo_VLA.data.generation.geometry_encoding import MAX_DEPTH_M, MIN_DEPTH_M, encode_depth


class DA3DepthCache:
    """Precompute and load offline ``depth_now``, ``future_geometry``, ``future_depth_residual``, and ``future_valid``."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        model_id: str = DA3DepthEstimator.DEFAULT_DA3_MODEL,
        device: str | torch.device = "cpu",
        img_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        img_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        estimator: DA3DepthEstimator | None = None,
        fallback_dirs: list[str | Path] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.fallback_dirs = [Path(d) for d in (fallback_dirs or []) if d]
        self.model_id = model_id
        self.device = torch.device(device)
        self.img_mean = tuple(float(v) for v in img_mean)
        self.img_std = tuple(float(v) for v in img_std)
        self._estimator = estimator
        self._normals = DepthNormalEstimator()
        self._memory_keys: set[str] = set()

    def _entry_path(self, key: str) -> Path:
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.pt"

    def _find_existing(self, key: str) -> Path | None:
        filename = f"{hashlib.sha1(key.encode('utf-8')).hexdigest()}.pt"
        for root in (self.cache_dir, *self.fallback_dirs):
            candidate = root / filename
            if candidate.is_file():
                return candidate
        return None

    def _manifest_path(self, manifest_id: str) -> Path:
        digest = hashlib.sha1(manifest_id.encode("utf-8")).hexdigest()
        return self.cache_dir / f"_manifest_{digest}.json"

    def _load_manifest(self, manifest_id: str) -> list[str] | None:
        filename = f"_manifest_{hashlib.sha1(manifest_id.encode('utf-8')).hexdigest()}.json"
        for root in (self.cache_dir, *self.fallback_dirs):
            candidate = root / filename
            if candidate.is_file():
                try:
                    data = json.loads(candidate.read_text(encoding="utf-8"))
                    keys = data.get("keys")
                    if isinstance(keys, list) and keys:
                        return [str(k) for k in keys]
                except Exception as exc:
                    logger.warning("Failed to read DA3 manifest {}: {}", candidate, exc)
        return None

    def _save_manifest(self, manifest_id: str, keys: list[str]) -> None:
        path = self._manifest_path(manifest_id)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"manifest_id": manifest_id, "keys": keys}), encoding="utf-8")
        os.replace(tmp, path)

    def _ensure_estimator(self) -> DA3DepthEstimator:
        if self._estimator is None:
            self._estimator = DA3DepthEstimator(model_id=self.model_id, device=self.device)
        return self._estimator

    def _to_uint8_hwc(self, normalized: torch.Tensor) -> np.ndarray:
        mean = torch.tensor(self.img_mean, device=normalized.device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(self.img_std, device=normalized.device, dtype=torch.float32).view(1, 3, 1, 1)
        px = (normalized.float() * std + mean).clamp(0.0, 1.0)
        return (px.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)

    def has_key(self, key: str) -> bool:
        if key in self._memory_keys:
            return True
        if self._find_existing(key) is not None:
            self._memory_keys.add(key)
            return True
        return False

    def load(self, key: str) -> dict[str, torch.Tensor] | None:
        path = self._find_existing(key)
        if path is None:
            return None
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            logger.warning("Failed to load cached DA3 depth {}: {}", path, exc)
            return None

    def precompute_item(
        self,
        key: str,
        present_frame: torch.Tensor,
        future_frames: torch.Tensor,
    ) -> Path:
        """Precompute depth, normals, valid mask, and depth residual for one sample.

        Args:
            key: unique cache key.
            present_frame: ``[3, H, W]`` normalized present frame.
            future_frames: ``[F, 3, H, W]`` normalized future frames.
        """
        if self.has_key(key):
            return self._entry_path(key)
        estimator = self._ensure_estimator()
        stacked = torch.cat([present_frame.unsqueeze(0), future_frames], dim=0)  # [1+F, 3, H, W]
        hwc = self._to_uint8_hwc(stacked)
        depths = estimator.predict(hwc)  # [1+F, H, W]
        d_now = np.clip(np.nan_to_num(depths[0], nan=1.0), MIN_DEPTH_M, MAX_DEPTH_M).astype(np.float32)
        d_fut = np.clip(np.nan_to_num(depths[1:], nan=1.0), MIN_DEPTH_M, MAX_DEPTH_M).astype(np.float32)
        h, w = d_now.shape
        focal = np.full(len(d_fut), 0.6 * w, dtype=np.float64)
        normals = self._normals.estimate(d_fut, focal)
        valid = np.isfinite(d_fut) & (d_fut > MIN_DEPTH_M) & (d_fut < MAX_DEPTH_M) & np.isfinite(normals).all(axis=-1)
        enc_now = encode_depth(d_now)[None, :, :]  # [1, H, W]
        enc_fut = np.where(valid, encode_depth(d_fut), 0.0)  # [F, H, W]
        residual = np.where(valid, enc_fut - enc_now, 0.0)[:, None, :, :].astype(np.float32)  # [F, 1, H, W]
        geom = np.concatenate(
            [enc_fut[:, None, :, :], np.where(valid[:, None], normals.transpose(0, 3, 1, 2), 0.0)],
            axis=1,
        ).astype(np.float32)

        payload = {
            "depth_now": torch.from_numpy(d_now[None, None, :, :]).to(torch.float16),
            "future_geometry": torch.from_numpy(geom).to(torch.float16),
            "future_depth_residual": torch.from_numpy(residual).to(torch.float16),
            "future_valid": torch.from_numpy(valid[:, None].astype(np.float32)).to(torch.float16),
        }
        path = self._entry_path(key)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)
        self._memory_keys.add(key)
        return path

    def precompute_dataset(
        self, dataset: Any, *, release_after: bool = True, manifest_id: str | None = None
    ) -> int:
        """Precompute DA3 depth + residual targets for ``dataset.iter_depth_frames()``."""
        if manifest_id is not None:
            cached_keys = self._load_manifest(manifest_id)
            if cached_keys and all(self.has_key(k) for k in cached_keys):
                if release_after:
                    self.release()
                logger.info(
                    "DA3DepthCache hit: reusing {} entries (0 regenerated; skipped dataset stream)",
                    len(cached_keys),
                )
                return 0
        iterator_fn = getattr(dataset, "iter_depth_frames", None)
        if iterator_fn is None:
            logger.warning("Dataset {} has no iter_depth_frames(); skipping DA3 precompute", type(dataset).__name__)
            if release_after:
                self.release()
            return 0
        count = 0
        skipped = 0
        seen_keys: list[str] = []
        try:
            for key, present_frame, future_frames in iterator_fn():
                seen_keys.append(key)
                if self.has_key(key):
                    skipped += 1
                    continue
                self.precompute_item(key, present_frame, future_frames)
                count += 1
            if manifest_id is not None and seen_keys:
                self._save_manifest(manifest_id, seen_keys)
        finally:
            if release_after:
                self.release()
        logger.info("DA3DepthCache ready: {} new, {} cached in {}", count, skipped, self.cache_dir)
        return count

    def attach_to_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Attach cached ``depth_now``, ``future_geometry``, ``future_depth_residual``, and ``future_valid``."""
        keys = batch.get("depth_key")
        if not keys or "future_geometry" in batch:
            return batch
        if isinstance(keys, str):
            keys = [keys]
        loaded = [self.load(k) for k in keys]
        if any(item is None for item in loaded):
            return batch
        out = dict(batch)
        for field in ("depth_now", "future_geometry", "future_depth_residual", "future_valid"):
            out[field] = torch.stack([item[field].float() for item in loaded], dim=0)
        return out

    def release(self) -> None:
        if self._estimator is not None:
            self._estimator.release()
            self._estimator = None
