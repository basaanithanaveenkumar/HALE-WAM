"""Unit tests for Halo_VLA.visualization.loss_share_plot.LossSharePlot."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
import pytest

from Halo_VLA.core.registry import VISUALIZERS
from Halo_VLA.visualization import register_visualizers
from Halo_VLA.visualization.loss_share_plot import LossSharePlot


def _assert_valid_webp(path: Path) -> None:
    """Verify path exists and decodes cleanly as a non-empty WebP image."""
    assert path.is_file()
    assert path.stat().st_size > 0
    with Image.open(path) as image:
        image.load()
        assert image.format == "WEBP"
        assert image.width > 0 and image.height > 0


def _sample_log_text() -> str:
    """Build deterministic synthetic loguru training lines with hand-worked loss values."""
    return "\n".join(
        [
            "2026-04-01 10:00:00.000 | INFO | trainer:run:42 - Starting training run",
            (
                "2026-04-01 10:00:01.100 | INFO | trainer:step:88 - "
                "Step 10/100 | lang=1.2500 act=0.5000 vis=0.7500 "
                "(flow_mse=0.4000 perc=0.2000 ssim=0.1000 temp=0.0500) total=2.5000"
            ),
            (
                "2026-04-01 10:00:01.105 | INFO | trainer:step:89 - "
                "world_model: rgb=0.3500 dino=0.2500 depth=0.1500"
            ),
            "2026-04-01 10:00:02.000 | DEBUG | checkpoint:save:19 - Saved latest.pt",
            (
                "2026-04-01 10:00:03.200 | INFO | trainer:step:88 - "
                "Step 20/100 | lang=0.8000 act=0.3000 vis=0.4000 "
                "(flow_mse=0.2000 perc=0.1000 ssim=0.0600 temp=0.0400) total=1.5000"
            ),
            (
                "2026-04-01 10:00:03.205 | INFO | trainer:step:89 - "
                "world_model: rgb=0.1800 dino=0.1200 depth=0.1000"
            ),
        ]
    )


class TestLossSharePlot:
    """Spec-driven tests for LossSharePlot parsing, rendering, and registry integration."""

    def test_registered_in_visualizers_registry(self) -> None:
        """Requirement: LossSharePlot is registered in VISUALIZERS under 'loss_share_plot'."""
        register_visualizers()
        assert "loss_share_plot" in VISUALIZERS
        assert VISUALIZERS.get("loss_share_plot") is LossSharePlot

    def test_parse_train_log_extracts_hand_worked_values(self, tmp_path: Path) -> None:
        """Requirement: parse_train_log parses Step and world_model lines accurately.

        Tolerance: 1e-6 absolute tolerance for IEEE-754 decimal float parsing.
        """
        log_path = tmp_path / "train.log"
        log_path.write_text(_sample_log_text(), encoding="utf-8")

        plotter = LossSharePlot()
        rows = plotter.parse_train_log(log_path)

        assert len(rows) == 2
        first, second = rows[0], rows[1]
        for row in rows:
            assert all(isinstance(val, float) for val in row.values())

        assert first["lang"] == pytest.approx(1.25, abs=1e-6)
        assert first["act"] == pytest.approx(0.50, abs=1e-6)
        assert first["vis"] == pytest.approx(0.75, abs=1e-6)
        assert first["flow_mse"] == pytest.approx(0.40, abs=1e-6)
        assert first["perc"] == pytest.approx(0.20, abs=1e-6)
        assert first["ssim"] == pytest.approx(0.10, abs=1e-6)
        assert first["temp"] == pytest.approx(0.05, abs=1e-6)
        assert first["total"] == pytest.approx(2.50, abs=1e-6)
        assert first.get("rgb", first.get("wm_rgb")) == pytest.approx(0.35, abs=1e-6)
        assert first.get("dino", first.get("wm_dino")) == pytest.approx(0.25, abs=1e-6)
        assert first.get("depth", first.get("wm_depth")) == pytest.approx(0.15, abs=1e-6)

        assert second["total"] == pytest.approx(1.50, abs=1e-6)
        assert second["lang"] == pytest.approx(0.80, abs=1e-6)

    def test_parse_train_log_returns_empty_for_empty_or_irrelevant_log(
        self, tmp_path: Path
    ) -> None:
        """Edge case: empty log or log without Step lines yields an empty list."""
        plotter = LossSharePlot()
        empty_log = tmp_path / "empty.log"
        empty_log.write_text("", encoding="utf-8")
        assert plotter.parse_train_log(empty_log) == []

        noise_log = tmp_path / "noise.log"
        noise_log.write_text("INFO | epoch finished\nWARNING | cache hit\n", encoding="utf-8")
        assert plotter.parse_train_log(noise_log) == []

    def test_render_returns_none_when_log_missing_or_empty(self, tmp_path: Path) -> None:
        """Requirement: render returns None when log_path does not exist or has no valid rows."""
        plotter = LossSharePlot()
        output_dir = tmp_path / "figures"

        assert plotter.render(output_dir, tmp_path / "missing_train.log") is None

        empty_log = tmp_path / "empty_train.log"
        empty_log.write_text("only unrelated lines\n", encoding="utf-8")
        assert plotter.render(output_dir, empty_log) is None

    def test_render_writes_valid_webp_for_valid_log(self, tmp_path: Path) -> None:
        """Requirement: render produces a valid WebP image when valid training rows exist."""
        log_path = tmp_path / "train.log"
        log_path.write_text(_sample_log_text(), encoding="utf-8")
        output_dir = tmp_path / "outputs" / "plots"

        plotter = LossSharePlot()
        saved_path = plotter.render(
            output_dir,
            log_path,
            title="Pretrain Loss Share",
            filename="custom_loss_share.webp",
        )

        assert saved_path == output_dir / "custom_loss_share.webp"
        assert saved_path is not None
        _assert_valid_webp(saved_path)

    def test_render_handles_single_step_without_world_model_line(
        self, tmp_path: Path
    ) -> None:
        """Edge case: single-step log without world_model breakdown renders default filename."""
        log_path = tmp_path / "single.log"
        log_path.write_text(
            "Step 1/10 | lang=0.50 act=0.25 vis=0.25 "
            "(flow_mse=0.10 perc=0.05 ssim=0.05 temp=0.05) total=1.00\n",
            encoding="utf-8",
        )
        output_dir = tmp_path / "single_out"

        saved_path = LossSharePlot().render(output_dir, log_path)
        assert saved_path == output_dir / "loss_share.webp"
        assert saved_path is not None
        _assert_valid_webp(saved_path)
