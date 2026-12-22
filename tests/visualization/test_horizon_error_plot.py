"""Unit tests for Halo_VLA.visualization.horizon_error_plot.HorizonErrorPlot."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image
import pytest
import torch

from Halo_VLA.core.registry import VISUALIZERS
from Halo_VLA.visualization import register_visualizers
from Halo_VLA.visualization.horizon_error_plot import HorizonErrorPlot


def _assert_valid_webp(path: Path) -> None:
    """Verify path exists and decodes cleanly as a non-empty WebP image."""
    assert path.is_file()
    assert path.stat().st_size > 0
    with Image.open(path) as image:
        image.load()
        assert image.format == "WEBP"
        assert image.width > 0 and image.height > 0


class TestHorizonErrorPlot:
    """Spec-driven tests for HorizonErrorPlot metrics, invariants, and rendering."""

    def test_registered_in_visualizers_registry(self) -> None:
        """Requirement: HorizonErrorPlot is registered in VISUALIZERS as 'horizon_error_plot'."""
        register_visualizers()
        assert "horizon_error_plot" in VISUALIZERS
        assert VISUALIZERS.get("horizon_error_plot") is HorizonErrorPlot

    def test_identical_predictions_yield_zero_l1_high_ssim_and_psnr(self) -> None:
        """Requirement: pred_rgb == gt_rgb gives l1_rgb == 0.0, ssim >= 0.99, high psnr.

        Tolerance: 1e-6 on L1 for fp32 arithmetic; SSIM >= 0.99 per spec.
        """
        generator = torch.Generator().manual_seed(17)
        gt_rgb = torch.rand((4, 3, 32, 32), generator=generator, dtype=torch.float32)

        metrics = HorizonErrorPlot().compute_horizon_metrics(gt_rgb.clone(), gt_rgb)

        assert set(metrics.keys()) == {"l1_rgb", "psnr", "ssim"}
        assert len(metrics["l1_rgb"]) == 4
        assert len(metrics["psnr"]) == 4
        assert len(metrics["ssim"]) == 4
        for step_idx in range(4):
            assert metrics["l1_rgb"][step_idx] == pytest.approx(0.0, abs=1e-6)
            assert metrics["ssim"][step_idx] >= 0.99
            assert metrics["psnr"][step_idx] >= 35.0

    def test_hand_worked_per_frame_l1_psnr_and_depth_mae(self) -> None:
        """Hand-worked check: constant per-frame offsets match exact L1, PSNR, and depth MAE.

        Tolerance: 1e-5 for L1/MAE; 5e-2 dB for PSNR to allow small numerical epsilon in log10.
        """
        gt_rgb = torch.full((3, 3, 32, 32), 0.25, dtype=torch.float32)
        offsets = [0.10, 0.20, 0.50]
        pred_rgb = torch.stack([gt_rgb[i] + offsets[i] for i in range(3)], dim=0)

        gt_depth = torch.ones((3, 1, 32, 32), dtype=torch.float32)
        depth_offsets = [0.0, 0.25, 0.75]
        pred_depth = torch.stack([gt_depth[i] + depth_offsets[i] for i in range(3)], dim=0)
        valid_mask = torch.ones((3, 1, 32, 32), dtype=torch.bool)

        metrics = HorizonErrorPlot().compute_horizon_metrics(
            pred_rgb,
            gt_rgb,
            pred_depth=pred_depth,
            gt_depth=gt_depth,
            valid_mask=valid_mask,
        )

        assert "depth_mae" in metrics
        for idx, delta in enumerate(offsets):
            expected_psnr = -10.0 * math.log10(delta * delta)
            assert metrics["l1_rgb"][idx] == pytest.approx(delta, abs=1e-5)
            assert metrics["psnr"][idx] == pytest.approx(expected_psnr, abs=5e-2)
            assert metrics["depth_mae"][idx] == pytest.approx(depth_offsets[idx], abs=1e-5)

        assert metrics["l1_rgb"][0] < metrics["l1_rgb"][1] < metrics["l1_rgb"][2]
        assert metrics["psnr"][0] > metrics["psnr"][1] > metrics["psnr"][2]

    def test_batched_and_unbatched_inputs_match(self) -> None:
        """Invariant: duplicating [F, 3, H, W] across batch B gives identical horizon metrics.

        Tolerance: 1e-5 across fp32 batch mean reduction.
        """
        generator = torch.Generator().manual_seed(29)
        gt_single = torch.rand((3, 3, 32, 32), generator=generator, dtype=torch.float32)
        pred_single = (gt_single + 0.15).clamp(0.0, 1.0)

        gt_batched = gt_single.unsqueeze(0).repeat(2, 1, 1, 1, 1)
        pred_batched = pred_single.unsqueeze(0).repeat(2, 1, 1, 1, 1)

        plotter = HorizonErrorPlot()
        single_metrics = plotter.compute_horizon_metrics(pred_single, gt_single)
        batched_metrics = plotter.compute_horizon_metrics(pred_batched, gt_batched)

        for key in ("l1_rgb", "psnr", "ssim"):
            assert batched_metrics[key] == pytest.approx(single_metrics[key], abs=1e-5)

    def test_invalid_shapes_and_empty_horizon_raise_value_error(self) -> None:
        """Invalid inputs: mismatched shapes or F == 0 raise ValueError."""
        plotter = HorizonErrorPlot()
        valid = torch.zeros((2, 3, 32, 32), dtype=torch.float32)
        mismatched = torch.zeros((3, 3, 32, 32), dtype=torch.float32)
        empty = torch.zeros((0, 3, 32, 32), dtype=torch.float32)

        with pytest.raises(ValueError):
            plotter.compute_horizon_metrics(valid, mismatched)
        with pytest.raises(ValueError):
            plotter.compute_horizon_metrics(empty, empty)

    def test_render_writes_valid_webp_with_and_without_depth(
        self, tmp_path: Path
    ) -> None:
        """Requirement: render writes valid WebP charts for RGB-only and RGB+depth inputs."""
        generator = torch.Generator().manual_seed(99)
        gt_rgb = torch.rand((4, 3, 32, 32), generator=generator, dtype=torch.float32)
        pred_rgb = (gt_rgb * 0.85 + 0.05).clamp(0.0, 1.0)
        gt_depth = torch.rand((4, 1, 32, 32), generator=generator, dtype=torch.float32)
        pred_depth = gt_depth + 0.1

        plotter = HorizonErrorPlot()
        rgb_path = plotter.render(tmp_path / "rgb", pred_rgb, gt_rgb)
        assert rgb_path == tmp_path / "rgb" / "horizon_error.webp"
        _assert_valid_webp(rgb_path)

        depth_path = plotter.render(
            tmp_path / "rgbd",
            pred_rgb,
            gt_rgb,
            pred_depth=pred_depth,
            gt_depth=gt_depth,
            dt_seconds=0.25,
            title="RGB-D Horizon Error",
            filename="rgbd_horizon.webp",
        )
        assert depth_path == tmp_path / "rgbd" / "rgbd_horizon.webp"
        _assert_valid_webp(depth_path)
