"""Disk-backed DINOv2 patch-feature cache precomputed once before training starts.

Mirrors :class:`~Halo_VLA.data.camera.session_calibration_cache.SessionCalibrationCache`:
a single DINOv2 teacher runs on the main device before the epoch loop, saves
normalized ``fp16`` patch tokens ``[F, rows * cols, D]`` atomically to disk, and
releases its GPU weights so DINOv2 occupies **0 MB of VRAM** during training.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
from loguru import logger

from Halo_VLA.nn.models.visual_prediction.dino_target_encoder import DinoTargetEncoder


class DinoTargetCache:
    """Precompute and load DINOv2 future-frame target tokens from disk."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        model_name: str = "vit_small_patch14_dinov2",
        pretrained: bool = True,
        img_size: int = 224,
        rows: int = 14,
        cols: int = 14,
        device: str | torch.device = "cpu",
        img_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        img_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        encoder: DinoTargetEncoder | None = None,
        fallback_dirs: list[str | Path] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.fallback_dirs = [Path(d) for d in (fallback_dirs or []) if d]
        self.model_name = model_name
        self.pretrained = bool(pretrained)
        self.img_size = int(img_size)
        self.rows = int(rows)
        self.cols = int(cols)
        self.device = torch.device(device)
        self.img_mean = tuple(float(v) for v in img_mean)
        self.img_std = tuple(float(v) for v in img_std)
        self._encoder: DinoTargetEncoder | None = encoder
        self._memory_keys: set[str] = set()

    def _entry_path(self, key: str) -> Path:
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.pt"

    def _find_existing(self, key: str) -> Path | None:
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
        filename = f"{digest}.pt"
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
                    logger.warning("Failed to read DINO manifest {}: {}", candidate, exc)
        return None

    def _save_manifest(self, manifest_id: str, keys: list[str]) -> None:
        path = self._manifest_path(manifest_id)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"manifest_id": manifest_id, "keys": keys}), encoding="utf-8")
        os.replace(tmp, path)

    def _ensure_encoder(self) -> DinoTargetEncoder:
        if self._encoder is None:
            self._encoder = DinoTargetEncoder(
                model_name=self.model_name,
                pretrained=self.pretrained,
                img_size=self.img_size,
            )
        self._encoder = self._encoder.to(self.device).eval()
        return self._encoder

    def _to_pixels(self, normalized: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(self.img_mean, device=normalized.device, dtype=normalized.dtype).view(1, 3, 1, 1)
        std = torch.tensor(self.img_std, device=normalized.device, dtype=normalized.dtype).view(1, 3, 1, 1)
        return (normalized * std + mean).clamp(0.0, 1.0)

    def has_key(self, key: str) -> bool:
        """Return True if cached DINOv2 targets already exist on disk for ``key``."""
        if key in self._memory_keys:
            return True
        if self._find_existing(key) is not None:
            self._memory_keys.add(key)
            return True
        return False

    def load(self, key: str) -> torch.Tensor | None:
        """Load cached ``[F, rows * cols, D]`` ``fp16`` tensor from disk, or ``None``."""
        path = self._find_existing(key)
        if path is None:
            return None
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            logger.warning("Failed to load cached DINOv2 target {}: {}", path, exc)
            return None

    def save(self, key: str, tokens: torch.Tensor) -> Path:
        """Atomically save ``tokens`` as ``fp16`` on disk."""
        path = self._entry_path(key)
        tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        torch.save(tokens.detach().to(device="cpu", dtype=torch.float16).contiguous(), tmp_path)
        os.replace(tmp_path, path)
        self._memory_keys.add(key)
        return path

    @torch.no_grad()
    def precompute_item(self, key: str, future_frames: torch.Tensor) -> Path:
        """Compute and cache DINOv2 patch tokens for one sample's ``future_frames [F, 3, H, W]``."""
        if self.has_key(key):
            return self._entry_path(key)
        encoder = self._ensure_encoder()
        pixels = self._to_pixels(future_frames.to(self.device, non_blocking=True).float())
        tokens = encoder(pixels, self.rows, self.cols)  # [F, rows * cols, D]
        return self.save(key, tokens)

    def precompute_dataset(
        self, dataset: Any, *, release_after: bool = True, manifest_id: str | None = None
    ) -> int:
        """Precompute DINOv2 targets for every item yielded by ``dataset.iter_dino_future_frames()``."""
        if manifest_id is not None:
            cached_keys = self._load_manifest(manifest_id)
            if cached_keys and all(self.has_key(k) for k in cached_keys):
                if release_after:
                    self.release()
                logger.info(
                    "DINOv2 target cache hit: reusing {} entries (0 regenerated; skipped dataset stream)",
                    len(cached_keys),
                )
                return 0
        iterator_fn = getattr(dataset, "iter_dino_future_frames", None)
        if iterator_fn is None:
            logger.warning("Dataset {} has no iter_dino_future_frames(); skipping DINO precompute", type(dataset).__name__)
            if release_after:
                self.release()
            return 0
        count = 0
        skipped = 0
        seen_keys: list[str] = []
        try:
            for key, future_frames in iterator_fn():
                seen_keys.append(key)
                if self.has_key(key):
                    skipped += 1
                    continue
                self.precompute_item(key, future_frames)
                count += 1
            if manifest_id is not None and seen_keys:
                self._save_manifest(manifest_id, seen_keys)
        finally:
            if release_after:
                self.release()
        logger.info(
            "DINOv2 target precompute complete: {} new, {} cached at {} (GPU model released: 0 MB in VRAM during training)",
            count,
            skipped,
            self.cache_dir,
        )
        return count

    def attach_to_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Attach ``future_dino_targets [B, F, P, D]`` when all items have cached ``dino_key`` entries."""
        if "future_dino_targets" in batch:
            return batch
        keys = batch.get("dino_key")
        if not keys or not isinstance(keys, (list, tuple)):
            return batch
        loaded: list[torch.Tensor] = []
        for key in keys:
            if not key:
                return batch
            tensor = self.load(str(key))
            if tensor is None:
                return batch
            loaded.append(tensor)
        if not loaded:
            return batch
        updated = dict(batch)
        updated["future_dino_targets"] = torch.stack(loaded, dim=0)
        return updated

    def release(self) -> None:
        """Drop the DINOv2 teacher model from GPU VRAM and clear the CUDA cache."""
        if self._encoder is not None:
            self._encoder.to("cpu")
            self._encoder = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
