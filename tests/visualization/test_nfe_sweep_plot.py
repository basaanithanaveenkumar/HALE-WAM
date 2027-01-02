"""Unit tests for Navik_VLA.visualization.nfe_sweep_plot.NfeSweepPlot."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
import pytest
import torch

from Navik_VLA.core.registry import VISUALIZERS
from Navik_VLA.visualization import register_visualizers
from Navik_VLA.visualization.nfe_sweep_plot import NfeSweepPlot


def _assert_valid_webp(path: Path) -> None:
    """Verify path exists and decodes cleanly as a non-empty WebP image."""
    assert path.is_file()
    assert path.stat().st_size > 0
    with Image.open(path) as image:
        image.load()
        assert image.format == "WEBP"
        assert image.width > 0 and image.height > 0


class TestNfeSweepPlot:
    """Spec-driven tests for NfeSweepPlot registry, validation, shapes, and WebP output."""

    def test_registered_in_visualizers_registry(self) -> None:
        """Requirement: NfeSweepPlot is registered in VISUALIZERS under 'nfe_sweep_plot'."""
        register_visualizers()
        assert "nfe_sweep_plot" in VISUALIZERS
        assert VISUALIZERS.get("nfe_sweep_plot") is NfeSweepPlot

    def test_render_empty_samples_raises_value_error(self, tmp_path: Path) -> None:
        """Requirement: empty samples_by_nfe raises ValueError."""
        with pytest.raises(ValueError):
            NfeSweepPlot().render(tmp_path, samples_by_nfe={})

    def test_render_accepts_3d_tensors_without_ground_truth(
        self, tmp_path: Path
    ) -> None:
        """Requirement: render accepts [3, H, W] tensors in [0, 1] with gt_rgb=None."""
        generator = torch.Generator().manual_seed(31)
        samples_by_nfe = {
            1: torch.rand((3, 24, 24), generator=generator, dtype=torch.float32),
            2: torch.rand((3, 24, 24), generator=generator, dtype=torch.float32),
            4: torch.rand((3, 24, 24), generator=generator, dtype=torch.float32),
        }

        saved_path = NfeSweepPlot().render(tmp_path / "no_gt", samples_by_nfe)

        assert saved_path == tmp_path / "no_gt" / "nfe_sweep.webp"
        _assert_valid_webp(saved_path)

    def test_render_accepts_4d_batch1_tensors_and_ground_truth(
        self, tmp_path: Path
    ) -> None:
        """Requirement: render accepts [1, 3, H, W] sample tensors and optional gt_rgb."""
        generator = torch.Generator().manual_seed(53)
        gt_rgb = torch.rand((1, 3, 24, 24), generator=generator, dtype=torch.float32)
        samples_by_nfe = {
            8: (gt_rgb * 0.95).clamp(0.0, 1.0),
            1: torch.rand((1, 3, 24, 24), generator=generator, dtype=torch.float32),
            4: (gt_rgb * 0.85).clamp(0.0, 1.0),
        }

        saved_path = NfeSweepPlot().render(
            tmp_path / "with_gt",
            samples_by_nfe,
            gt_rgb=gt_rgb,
            title="MeanFlow NFE Sweep",
            filename="meanflow_nfe.webp",
        )

        assert saved_path == tmp_path / "with_gt" / "meanflow_nfe.webp"
        _assert_valid_webp(saved_path)

    def test_render_single_nfe_entry_edge_case(self, tmp_path: Path) -> None:
        """Edge case: single-entry samples_by_nfe renders a valid WebP image."""
        sample = torch.full((3, 16, 16), 0.5, dtype=torch.float32)
        gt_rgb = torch.full((3, 16, 16), 0.5, dtype=torch.float32)

        saved_path = NfeSweepPlot().render(
            tmp_path / "single_nfe",
            {1: sample},
            gt_rgb=gt_rgb,
        )

        assert saved_path == tmp_path / "single_nfe" / "nfe_sweep.webp"
        _assert_valid_webp(saved_path)

    def test_render_rejects_invalid_tensor_shapes(self, tmp_path: Path) -> None:
        """Invalid inputs: non-RGB channel count or 2D tensor raises ValueError."""
        plotter = NfeSweepPlot()
        with pytest.raises(ValueError):
            plotter.render(tmp_path, {1: torch.zeros((16, 16), dtype=torch.float32)})
        with pytest.raises(ValueError):
            plotter.render(tmp_path, {1: torch.zeros((2, 16, 16), dtype=torch.float32)})
        with pytest.raises(ValueError):
            plotter.render(tmp_path, {1: torch.zeros((2, 3, 16, 16), dtype=torch.float32)})
