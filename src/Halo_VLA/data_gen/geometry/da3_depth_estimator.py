"""Offline Apache-2.0 monocular depth estimator (DA3-SMALL with Depth-Anything-V2-Small fallback)."""

from __future__ import annotations

import numpy as np
import torch
from loguru import logger


class DA3DepthEstimator:
    """Estimate dense depth maps ``[N, H, W]`` in metres using Apache-2.0 lightweight models.

    Prefers ``depth-anything/DA3-SMALL`` (via ``depth_anything_3``) when installed, and
    falls back cleanly to ``depth-anything/Depth-Anything-V2-Small-hf`` (Apache-2.0,
    via ``transformers``). Intended strictly for offline precomputation, never training loops.
    """

    DEFAULT_DA3_MODEL = "depth-anything/DA3-SMALL"
    FALLBACK_DA2_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"

    def __init__(
        self,
        model_id: str = DEFAULT_DA3_MODEL,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        self._backend: str | None = None
        self._model = None
        self._processor = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from depth_anything_3.api import DepthAnything3  # type: ignore[import-not-found]

            self._model = DepthAnything3.from_pretrained(self.model_id).to(self.device).eval()
            self._backend = "da3"
            logger.info("Loaded offline depth teacher {} (depth_anything_3, Apache-2.0)", self.model_id)
            return
        except ImportError:
            logger.info(
                "depth_anything_3 not installed; using Apache-2.0 fallback {} via transformers",
                self.FALLBACK_DA2_MODEL,
            )
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self._processor = AutoImageProcessor.from_pretrained(self.FALLBACK_DA2_MODEL)
        self._model = AutoModelForDepthEstimation.from_pretrained(self.FALLBACK_DA2_MODEL).to(self.device).eval()
        self._backend = "transformers_da2"
        logger.info("Loaded offline depth teacher {} (transformers, Apache-2.0)", self.FALLBACK_DA2_MODEL)

    @torch.no_grad()
    def predict(self, frames_rgb: np.ndarray | torch.Tensor) -> np.ndarray:
        """Predict depth maps ``[N, H, W]`` (float32 metres-scale) from RGB images ``[N, H, W, 3]`` in ``[0, 255]``."""
        self._load()
        if isinstance(frames_rgb, torch.Tensor):
            arr = frames_rgb.detach().cpu().numpy()
        else:
            arr = np.asarray(frames_rgb)
        if arr.ndim == 3:
            arr = arr[None]
        n, h, w, _ = arr.shape
        if self._backend == "da3":
            from PIL import Image

            pil_imgs = [Image.fromarray(img.astype(np.uint8)) for img in arr]
            pred = self._model.inference(pil_imgs)
            depths = np.asarray(pred.depth, dtype=np.float32)  # [N, H', W']
            if depths.shape[-2:] != (h, w):
                t_d = torch.from_numpy(depths).unsqueeze(1)
                depths = torch.nn.functional.interpolate(t_d, size=(h, w), mode="bilinear", align_corners=False).squeeze(1).numpy()
            return np.clip(depths, 0.05, 50.0)

        from PIL import Image

        pil_imgs = [Image.fromarray(img.astype(np.uint8)) for img in arr]
        inputs = self._processor(images=pil_imgs, return_tensors="pt").to(self.device)
        outputs = self._model(**inputs)
        pred_depth = outputs.predicted_depth  # [N, H', W']
        pred_depth = torch.nn.functional.interpolate(
            pred_depth.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
        ).squeeze(1)
        # Convert positive disparity-like output into pseudo-metric tabletop depth in [0.1, 5.0] m.
        d_np = pred_depth.detach().float().cpu().numpy()
        out = np.empty((n, h, w), dtype=np.float32)
        for i in range(n):
            d = d_np[i]
            d_min, d_max = float(np.nanmin(d)), float(np.nanmax(d))
            norm = (d - d_min) / max(d_max - d_min, 1e-6)
            out[i] = 0.2 + (1.0 - norm) * 2.8
        return out

    def release(self) -> None:
        """Drop model weights and free GPU cache after offline precomputation."""
        self._model = None
        self._processor = None
        self._backend = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
