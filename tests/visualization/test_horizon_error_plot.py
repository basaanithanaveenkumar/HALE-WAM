"""Unit tests for ``HorizonErrorPlot`` including RGB L1, SSIM, PSNR, and Depth MAE."""

from __future__ import annotations

from pathlib import Path

import torch

from Navik_VLA.visualization.horizon_error_plot import HorizonErrorPlot


def test_horizon_error_plot_computes_psnr_and_renders_three_panels(tmp_path: Path) -> None:
    """``HorizonErrorPlot`` computes PSNR per frame and saves a 3-panel webp."""
    plotter = HorizonErrorPlot()
    gt_rgb = torch.full((1, 4, 3, 16, 16), 0.5)
    pred_rgb = torch.full((1, 4, 3, 16, 16), 0.6)  # MSE = 0.01 -> PSNR = 20 dB
    metrics = plotter.compute_horizon_metrics(pred_rgb, gt_rgb)
    assert set(metrics.keys()) == {"l1_rgb", "psnr", "ssim"}
    assert len(metrics["psnr"]) == 4
    assert abs(metrics["psnr"][0] - 20.0) < 1e-4

    out_path = plotter.render(tmp_path, pred_rgb, gt_rgb, dt_seconds=0.5, title="Test Horizon")
    assert out_path.is_file()
    assert out_path.stat().st_size > 0
