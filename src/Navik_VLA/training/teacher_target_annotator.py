"""On-the-fly teacher target annotator used during WebDataset shard conversion.

Wraps a source dataset and computes frozen teacher targets (DINOv2 patch tokens and
DA3-SMALL metric depth / normals / log-depth residual) once per sample while WebDataset
shards are written, then releases the teacher models from GPU memory so WebDataset is
the single unified cache across all training stages.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch.utils.data import IterableDataset

from Navik_VLA.data.generation.geometry.da3_depth_estimator import DA3DepthEstimator
from Navik_VLA.data.generation.geometry.depth_normal_estimator import DepthNormalEstimator
from Navik_VLA.data.generation.geometry_encoding import MAX_DEPTH_M, MIN_DEPTH_M, encode_depth
from Navik_VLA.nn.models.visual_prediction.dino_target_encoder import DinoTargetEncoder
from Navik_VLA.nn.models.visual_prediction.world_model_targets import WorldModelTargets


class TeacherTargetAnnotator(IterableDataset):
    """Stream wrapper that attaches DINOv2 and DA3 depth targets to each dataset sample.

    Designed to wrap ``source_dataset`` immediately before ``WebDatasetAdapter.prepare()``
    so teachers execute only when shards are created and occupy 0 MB VRAM during training.
    """

    def __init__(
        self,
        dataset: Any,
        *,
        targets: tuple[str, ...] | list[str] = (),
        img_size: int = 224,
        dit_patch_size: int = 8,
        dino_model_name: str = "vit_small_patch14_dinov2",
        dino_pretrained: bool = True,
        depth_model_id: str = DA3DepthEstimator.DEFAULT_DA3_MODEL,
        device: str | torch.device = "cpu",
        img_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        img_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        dino_encoder: Any | None = None,
        depth_estimator: Any | None = None,
    ) -> None:
        super().__init__()
        self.dataset = dataset
        self.target_spec = WorldModelTargets(targets) if targets else None
        self.need_dino = bool(self.target_spec is not None and self.target_spec.has_dino)
        self.need_depth = bool(
            self.target_spec is not None
            and (
                self.target_spec.has_depth
                or self.target_spec.has_depth_residual
                or self.target_spec.has_normal
            )
        )
        self.img_size = int(img_size)
        self.dit_patch_size = max(1, int(dit_patch_size))
        self.rows = self.img_size // self.dit_patch_size
        self.cols = self.img_size // self.dit_patch_size
        self.dino_model_name = str(dino_model_name)
        self.dino_pretrained = bool(dino_pretrained)
        self.depth_model_id = str(depth_model_id)
        self.device = torch.device(device)
        self.img_mean = tuple(float(v) for v in img_mean)
        self.img_std = tuple(float(v) for v in img_std)
        self._dino_encoder = dino_encoder
        self._dino_ready: bool = False  # track one-time device/eval setup for DINO encoder
        self._depth_estimator = depth_estimator
        self._normals = DepthNormalEstimator()

    @staticmethod
    def needs_teachers(config: Any | None) -> bool:
        """Return ``True`` when ``config`` enables a visual world model with DINO or depth targets."""
        if config is None:
            return False
        if not getattr(config, "enable_visual_dit", False):
            return False
        raw_targets = getattr(config, "world_model_targets", None)
        if not raw_targets:
            return False
        spec = WorldModelTargets(raw_targets)
        return bool(spec.has_dino or spec.has_depth or spec.has_depth_residual or spec.has_normal)

    @staticmethod
    def teacher_fingerprint_spec(config: Any | None) -> dict[str, Any] | None:
        """Return a deterministic dict of teacher settings for WebDataset shard fingerprinting."""
        if not TeacherTargetAnnotator.needs_teachers(config):
            return None
        spec = WorldModelTargets(getattr(config, "world_model_targets", ()))
        entry: dict[str, Any] = {
            "targets": list(spec.names),
            "img_size": int(getattr(config, "img_size", 224)),
            "dit_patch_size": int(getattr(config, "dit_patch_size", 8)),
        }
        if spec.has_dino:
            entry["dino_model_name"] = str(getattr(config, "dino_model_name", "vit_small_patch14_dinov2"))
            entry["dino_pretrained"] = bool(getattr(config, "dino_pretrained", True))
        if spec.has_depth or spec.has_depth_residual or spec.has_normal:
            entry["depth_teacher"] = DA3DepthEstimator.DEFAULT_DA3_MODEL
        return entry

    @classmethod
    def from_config(
        cls,
        dataset: Any,
        config: Any,
        *,
        device: str | torch.device = "cpu",
    ) -> TeacherTargetAnnotator:
        """Construct an annotator matching ``NavikVLMConfig`` world-model teacher settings."""
        return cls(
            dataset,
            targets=tuple(getattr(config, "world_model_targets", ())),
            img_size=int(getattr(config, "img_size", 224)),
            dit_patch_size=int(getattr(config, "dit_patch_size", 8)),
            dino_model_name=str(getattr(config, "dino_model_name", "vit_small_patch14_dinov2")),
            dino_pretrained=bool(getattr(config, "dino_pretrained", True)),
            depth_model_id=DA3DepthEstimator.DEFAULT_DA3_MODEL,
            device=device,
            img_mean=tuple(getattr(config, "img_mean", (0.485, 0.456, 0.406))),
            img_std=tuple(getattr(config, "img_std", (0.229, 0.224, 0.225))),
        )

    def __len__(self) -> int:
        if hasattr(self.dataset, "__len__"):
            return len(self.dataset)
        raise TypeError(f"{type(self.dataset).__name__} has no len()")

    def _ensure_dino_encoder(self) -> Any:
        if self._dino_encoder is None:
            self._dino_encoder = DinoTargetEncoder(
                model_name=self.dino_model_name,
                pretrained=self.dino_pretrained,
                img_size=self.img_size,
            )  # lazy-load frozen DINOv2 teacher on first sample
            self._dino_ready = False
        if not self._dino_ready:
            if hasattr(self._dino_encoder, "to"):
                self._dino_encoder = self._dino_encoder.to(self.device)  # move to teacher device once
            if hasattr(self._dino_encoder, "eval"):
                self._dino_encoder.eval()  # freeze dropout / batchnorm once
            self._dino_ready = True
        return self._dino_encoder

    def _ensure_depth_estimator(self) -> Any:
        if self._depth_estimator is None:
            self._depth_estimator = DA3DepthEstimator(
                model_id=self.depth_model_id,
                device=self.device,
            )  # lazy-load frozen DA3 depth teacher on first sample
        return self._depth_estimator

    def _to_pixels(self, normalized: torch.Tensor) -> torch.Tensor:
        """Invert dataset normalization ``[N, 3, H, W]`` back to ``[0, 1]`` RGB pixels."""
        mean = torch.tensor(self.img_mean, device=normalized.device, dtype=normalized.dtype).view(1, 3, 1, 1)
        std = torch.tensor(self.img_std, device=normalized.device, dtype=normalized.dtype).view(1, 3, 1, 1)
        pixels = normalized * std + mean  # [N, 3, H, W] unnormalized RGB
        return pixels.clamp(0.0, 1.0)  # [N, 3, H, W] bounded to [0, 1]

    def _to_uint8_hwc(self, normalized: torch.Tensor) -> np.ndarray:
        """Convert normalized ``[N, 3, H, W]`` frames into ``uint8 [N, H, W, 3]`` RGB."""
        pixels = self._to_pixels(normalized.float())  # [N, 3, H, W] in [0, 1]
        hwc = pixels.permute(0, 2, 3, 1).cpu().numpy() * 255.0  # [N, H, W, 3] float
        return hwc.round().astype(np.uint8)  # [N, H, W, 3] uint8

    @torch.no_grad()
    def _compute_dino_targets(self, future_frames: torch.Tensor) -> torch.Tensor:
        """Compute ``fp16`` DINOv2 patch targets ``[F, rows * cols, D]`` for ``future_frames [F, 3, H, W]``."""
        encoder = self._ensure_dino_encoder()  # ensure frozen DINOv2 teacher is ready
        frames_dev = future_frames.to(self.device, non_blocking=True).float()  # [F, 3, H, W]
        pixels = self._to_pixels(frames_dev)  # [F, 3, H, W] in [0, 1]
        tokens = encoder(pixels, self.rows, self.cols)  # [F, rows * cols, D]
        return tokens.detach().to(device="cpu", dtype=torch.float16).contiguous()  # [F, P, D] fp16

    def _compute_depth_targets(
        self,
        present_frame: torch.Tensor,
        future_frames: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute ``fp16`` DA3 depth, surface normals, validity mask, and log-depth residual."""
        estimator = self._ensure_depth_estimator()  # ensure frozen depth teacher is ready
        stacked = torch.cat([present_frame.unsqueeze(0), future_frames], dim=0)  # [1 + F, 3, H, W]
        hwc = self._to_uint8_hwc(stacked)  # [1 + F, H, W, 3] uint8
        depths = estimator.predict(hwc)  # [1 + F, H, W] metric depth (meters)
        raw_fut = depths[1:]  # [F, H, W] raw depth before NaN fill
        depth_ok = (
            np.isfinite(raw_fut)
            & (raw_fut > MIN_DEPTH_M)
            & (raw_fut < MAX_DEPTH_M)
        )  # [F, H, W] reject NaN/inf/out-of-range before replacing NaNs
        d_now = np.clip(np.nan_to_num(depths[0], nan=1.0), MIN_DEPTH_M, MAX_DEPTH_M).astype(np.float32)  # [H, W]
        d_fut = np.clip(np.nan_to_num(raw_fut, nan=1.0), MIN_DEPTH_M, MAX_DEPTH_M).astype(np.float32)  # [F, H, W]
        width = d_now.shape[1]
        focal = np.full(len(d_fut), 0.6 * width, dtype=np.float64)  # approximate pinhole focal length
        normals = self._normals.estimate(d_fut, focal)  # [F, H, W, 3]
        valid = depth_ok & np.isfinite(normals).all(axis=-1)  # [F, H, W] final boolean validity mask
        enc_now = encode_depth(d_now)[None, :, :]  # [1, H, W] log-encoded present depth
        enc_fut = np.where(valid, encode_depth(d_fut), 0.0)  # [F, H, W] log-encoded future depth
        residual = np.where(valid, enc_fut - enc_now, 0.0)[:, None, :, :].astype(np.float32)  # [F, 1, H, W]
        normals_chw = np.where(valid[:, None], normals.transpose(0, 3, 1, 2), 0.0)  # [F, 3, H, W]
        geom = np.concatenate([enc_fut[:, None, :, :], normals_chw], axis=1).astype(np.float32)  # [F, 4, H, W]
        return {
            "depth_now": torch.from_numpy(d_now[None, None, :, :]).to(torch.float16).contiguous(),  # [1, 1, H, W]
            "future_geometry": torch.from_numpy(geom).to(torch.float16).contiguous(),  # [F, 4, H, W]
            "future_depth_residual": torch.from_numpy(residual).to(torch.float16).contiguous(),  # [F, 1, H, W]
            "future_valid": torch.from_numpy(valid[:, None].astype(np.float32)).to(torch.float16).contiguous(),  # [F, 1, H, W]
        }

    def annotate_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Return a copy of ``sample`` enriched with enabled teacher targets and legacy keys stripped."""
        enriched = dict(sample)  # shallow copy so source sample is never mutated in place
        enriched.pop("dino_key", None)  # legacy separate-cache key no longer needed
        enriched.pop("depth_key", None)  # legacy separate-cache key no longer needed

        future_frames = enriched.get("future_frames")
        has_future = torch.is_tensor(future_frames) and future_frames.size(0) > 0
        if self.need_dino and "future_dino_targets" not in enriched and has_future:
            enriched["future_dino_targets"] = self._compute_dino_targets(future_frames)  # [F, P, D] fp16

        images = enriched.get("images")
        if (
            self.need_depth
            and "future_geometry" not in enriched
            and has_future
            and torch.is_tensor(images)
            and images.size(0) > 0
        ):
            present_frame = images[-1]  # [3, H, W] most recent observed frame
            depth_targets = self._compute_depth_targets(present_frame, future_frames)
            enriched.update(depth_targets)

        return enriched

    def __iter__(self) -> Iterator[dict[str, Any]]:
        dino_count = 0
        depth_count = 0
        total_count = 0
        try:
            for sample in self.dataset:
                had_dino = "future_dino_targets" in sample
                had_geom = "future_geometry" in sample
                annotated = self.annotate_sample(sample)
                total_count += 1
                if not had_dino and "future_dino_targets" in annotated:
                    dino_count += 1
                if not had_geom and "future_geometry" in annotated:
                    depth_count += 1
                yield annotated
        finally:
            self.release()  # always free teacher GPU weights when shard conversion ends
            logger.info(
                "TeacherTargetAnnotator finished {} samples (dino={}, da3_depth={}; teacher models released from GPU)",
                total_count,
                dino_count,
                depth_count,
            )

    def release(self) -> None:
        """Unload DINOv2 and DA3 teacher models from GPU memory."""
        if self._dino_encoder is not None:
            if hasattr(self._dino_encoder, "to"):
                self._dino_encoder.to("cpu")  # offload weights from VRAM
            self._dino_encoder = None
        self._dino_ready = False
        if self._depth_estimator is not None:
            if hasattr(self._depth_estimator, "release"):
                self._depth_estimator.release()  # release depth estimator GPU memory
            self._depth_estimator = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # reclaim cached GPU blocks
