"""Unit tests for offline DA3DepthCache using a fake estimator (no network or VRAM)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from Halo_VLA.data.generation.geometry.da3_depth_cache import DA3DepthCache


class _FakeDepthEstimator:
    def __init__(self) -> None:
        self.released = False

    def predict(self, frames_rgb: np.ndarray) -> np.ndarray:
        n, h, w, _ = frames_rgb.shape
        out = np.empty((n, h, w), dtype=np.float32)
        for i in range(n):
            out[i] = 0.8 + 0.1 * i
        return out

    def release(self) -> None:
        self.released = True


def test_da3_depth_cache_precomputes_residual_and_attaches(tmp_path: Path) -> None:
    est = _FakeDepthEstimator()
    cache = DA3DepthCache(tmp_path / "da3", estimator=est)

    present = torch.zeros(3, 16, 16)
    futures = torch.zeros(3, 3, 16, 16)
    cache.precompute_item("k1", present, futures)
    assert cache.has_key("k1")

    batch = {"depth_key": ["k1"]}
    attached = cache.attach_to_batch(batch)
    assert attached["depth_now"].shape == (1, 1, 1, 16, 16)
    assert attached["future_geometry"].shape == (1, 3, 4, 16, 16)
    assert attached["future_depth_residual"].shape == (1, 3, 1, 16, 16)
    assert attached["future_valid"].shape == (1, 3, 1, 16, 16)
    # Depth increases monotonically across future frames -> residual > 0.
    assert attached["future_depth_residual"][0, 0].mean().item() > 0.0
    assert attached["future_depth_residual"][0, 2].mean().item() > attached["future_depth_residual"][0, 0].mean().item()

    cache.release()
    assert est.released is True
