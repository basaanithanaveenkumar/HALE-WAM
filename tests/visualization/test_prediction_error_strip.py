"""Unit tests for Navik_VLA.visualization.prediction_error_strip.PredictionErrorStrip."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
import pytest
import torch

from Navik_VLA.core.registry import VISUALIZERS
from Navik_VLA.visualization import register_visualizers
from Navik_VLA.visualization.prediction_error_strip import PredictionErrorStrip


def _assert_valid_webp(path: Path) -> None:
    """Verify path exists and decodes cleanly as a non-empty WebP image."""
    assert path.is_file()
    assert path.stat().st_size > 0
    with Image.open(path) as image:
        image.load()
        assert image.format == "WEBP"
        assert image.width > 0 and image.height > 0


class TestPredictionErrorStrip:
    """Spec-driven tests for motion weights, bounds, errors, and strip rendering."""

    def test_registered_in_visualizers_registry(self) -> None:
        """Requirement: PredictionErrorStrip is registered as 'prediction_error_strip'."""
        register_visualizers()
        assert "prediction_error_strip" in VISUALIZERS
        assert VISUALIZERS.get("prediction_error_strip") is PredictionErrorStrip

    def test_static_frames_produce_unit_motion_weights(self) -> None:
        """Requirement: static frames (gt_rgb == present_rgb) produce all 1.0 weights.

        Tolerance: 1e-6 for exact fp32 zero-difference weight evaluation.
        """
        generator = torch.Generator().manual_seed(7)
        present_rgb = torch.rand((3, 20, 24), generator=generator, dtype=torch.float32)
        gt_rgb = present_rgb.unsqueeze(0).repeat(3, 1, 1, 1)

        weights = PredictionErrorStrip().compute_motion_weights(
            gt_rgb, present_rgb, alpha=4.0, tau=0.15
        )

        assert weights.shape == (3, 1, 20, 24)
        assert torch.allclose(weights, torch.ones_like(weights), atol=1e-6)

    def test_motion_weights_respect_bounds_zero_alpha_and_monotonicity(self) -> None:
        """Invariant: weights lie in [1.0, 1.0 + alpha], equal 1.0 at alpha=0, grow with motion.

        Tolerance: 1e-6 boundary slack for fp32 arithmetic.
        """
        present_rgb = torch.zeros((3, 16, 16), dtype=torch.float32)
        low_motion = torch.full((1, 3, 16, 16), 0.05, dtype=torch.float32)
        high_motion = torch.full((1, 3, 16, 16), 0.90, dtype=torch.float32)
        gt_rgb = torch.cat([low_motion, high_motion], dim=0)

        strip = PredictionErrorStrip()
        alpha = 3.5
        weights = strip.compute_motion_weights(gt_rgb, present_rgb, alpha=alpha, tau=0.15)

        assert weights.shape == (2, 1, 16, 16)
        assert float(weights.min().item()) >= 1.0 - 1e-6
        assert float(weights.max().item()) <= 1.0 + alpha + 1e-6
        assert torch.all(weights[1] > weights[0])

        zero_alpha_weights = strip.compute_motion_weights(
            gt_rgb, present_rgb, alpha=0.0, tau=0.15
        )
        assert torch.allclose(
            zero_alpha_weights, torch.ones_like(zero_alpha_weights), atol=1e-6
        )

    def test_compute_motion_weights_rejects_invalid_alpha_or_tau(self) -> None:
        """Invalid inputs: alpha < 0 or tau <= 0 raise ValueError."""
        present_rgb = torch.zeros((3, 12, 12), dtype=torch.float32)
        gt_rgb = torch.zeros((2, 3, 12, 12), dtype=torch.float32)
        strip = PredictionErrorStrip()

        with pytest.raises(ValueError):
            strip.compute_motion_weights(gt_rgb, present_rgb, alpha=-0.1, tau=0.15)
        with pytest.raises(ValueError):
            strip.compute_motion_weights(gt_rgb, present_rgb, alpha=4.0, tau=0.0)
        with pytest.raises(ValueError):
            strip.compute_motion_weights(gt_rgb, present_rgb, alpha=4.0, tau=-0.2)

    def test_render_writes_valid_webp_and_subsamples_to_max_frames(
        self, tmp_path: Path
    ) -> None:
        """Requirement: render writes valid WebP for normal and F > max_frames horizons."""
        generator = torch.Generator().manual_seed(123)
        present_rgb = torch.rand((3, 24, 24), generator=generator, dtype=torch.float32)
        gt_rgb = torch.rand((6, 3, 24, 24), generator=generator, dtype=torch.float32)
        pred_rgb = (gt_rgb * 0.8 + 0.1).clamp(0.0, 1.0)

        strip = PredictionErrorStrip()
        default_path = strip.render(tmp_path / "default", present_rgb, pred_rgb[:3], gt_rgb[:3])
        assert default_path == tmp_path / "default" / "prediction_error_strip.webp"
        _assert_valid_webp(default_path)

        capped_path = strip.render(
            tmp_path / "capped",
            present_rgb,
            pred_rgb,
            gt_rgb,
            alpha=2.5,
            tau=0.20,
            dt_seconds=0.25,
            max_frames=2,
            title="Motion-Weighted Error Strip",
            filename="strip_2frames.webp",
        )
        assert capped_path == tmp_path / "capped" / "strip_2frames.webp"
        _assert_valid_webp(capped_path)

    def test_render_rejects_invalid_hyperparameters(self, tmp_path: Path) -> None:
        """Invalid inputs: render propagates ValueError when alpha < 0 or tau <= 0."""
        present_rgb = torch.zeros((3, 16, 16), dtype=torch.float32)
        pred_rgb = torch.zeros((2, 3, 16, 16), dtype=torch.float32)
        gt_rgb = torch.zeros((2, 3, 16, 16), dtype=torch.float32)
        strip = PredictionErrorStrip()

        with pytest.raises(ValueError):
            strip.render(tmp_path, present_rgb, pred_rgb, gt_rgb, alpha=-1.0)
        with pytest.raises(ValueError):
            strip.render(tmp_path, present_rgb, pred_rgb, gt_rgb, tau=0.0)
