"""Unit tests for Navik_VLA.visualization.project_theme.ProjectPageTheme."""

from __future__ import annotations

from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import pytest

from Navik_VLA.visualization.project_theme import ProjectPageTheme

HEX_COLOR_PATTERN = re.compile(r"^#[0-9a-f]{6}$")


def _assert_valid_webp(path: Path) -> tuple[int, int]:
    """Verify path exists, is non-empty, and decodes as a valid WebP image."""
    assert path.is_file()
    assert path.stat().st_size > 0
    with Image.open(path) as image:
        image.load()
        assert image.format == "WEBP"
        width, height = image.size
    assert width > 0 and height > 0
    return width, height


class TestProjectPageTheme:
    """Spec-driven tests for the frozen warm light-red project-page palette and helpers."""

    def test_palette_constants_match_frozen_spec(self) -> None:
        """Requirement: all 11 frozen palette hex constants match exact spec values."""
        expected = {
            "INK": "#35171a",
            "MUTED": "#6d4a4c",
            "RED": "#b81d2c",
            "WINE": "#701329",
            "ROSE": "#d99ca2",
            "CORAL": "#e2674f",
            "SLATE": "#4d5873",
            "BLUE": "#2c7bb6",
            "PAPER": "#ffffff",
            "GRID": "#efe5e2",
            "SPINE": "#c8b8b5",
        }
        for attr_name, hex_value in expected.items():
            actual = getattr(ProjectPageTheme, attr_name)
            assert actual == hex_value
            assert HEX_COLOR_PATTERN.match(actual) is not None

    def test_apply_axes_sets_title_and_axis_labels(self) -> None:
        """Requirement: apply_axes configures title, xlabel, and ylabel and returns None."""
        theme = ProjectPageTheme()
        figure, axes = plt.subplots(figsize=(3.0, 2.0))
        try:
            result = theme.apply_axes(
                axes,
                title="Horizon Error",
                xlabel="Lead time (s)",
                ylabel="L1 RGB",
            )
            assert result is None
            assert axes.get_title() == "Horizon Error"
            assert axes.get_xlabel() == "Lead time (s)"
            assert axes.get_ylabel() == "L1 RGB"
        finally:
            plt.close(figure)

    def test_apply_axes_defaults_optional_labels_to_empty(self) -> None:
        """Edge case: apply_axes defaults xlabel and ylabel to empty strings."""
        theme = ProjectPageTheme()
        figure, axes = plt.subplots(figsize=(2.5, 2.0))
        try:
            theme.apply_axes(axes, title="Minimal Title")
            assert axes.get_title() == "Minimal Title"
            assert axes.get_xlabel() == ""
            assert axes.get_ylabel() == ""
        finally:
            plt.close(figure)

    def test_save_webp_creates_parents_writes_webp_and_closes_figure(
        self, tmp_path: Path
    ) -> None:
        """Requirement: save_webp creates parent dirs, writes WebP, closes fig, returns path."""
        theme = ProjectPageTheme()
        figure, axes = plt.subplots(figsize=(2.5, 1.8))
        axes.plot([0.0, 1.0, 2.0], [0.2, 0.5, 0.9])
        theme.apply_axes(axes, title="Test Curve", xlabel="Step", ylabel="Loss")
        figure_number = figure.number

        output_path = tmp_path / "nested" / "charts" / "sample.webp"
        returned_path = theme.save_webp(figure, output_path)

        assert returned_path == output_path
        assert not plt.fignum_exists(figure_number)
        _assert_valid_webp(output_path)

    def test_save_webp_dpi_scales_pixel_dimensions(self, tmp_path: Path) -> None:
        """Invariant: higher DPI yields strictly larger output WebP pixel dimensions."""
        theme = ProjectPageTheme()

        low_figure, low_axes = plt.subplots(figsize=(2.4, 1.8))
        low_axes.plot([0.0, 1.0], [0.0, 1.0])
        low_path = theme.save_webp(low_figure, tmp_path / "low_dpi.webp", dpi=80)

        high_figure, high_axes = plt.subplots(figsize=(2.4, 1.8))
        high_axes.plot([0.0, 1.0], [0.0, 1.0])
        high_path = theme.save_webp(high_figure, tmp_path / "high_dpi.webp", dpi=200)

        low_width, low_height = _assert_valid_webp(low_path)
        high_width, high_height = _assert_valid_webp(high_path)
        assert high_width > low_width
        assert high_height > low_height

    def test_save_webp_rejects_non_positive_dpi(self, tmp_path: Path) -> None:
        """Invalid input: non-positive DPI raises ValueError."""
        theme = ProjectPageTheme()
        figure, axes = plt.subplots(figsize=(2.0, 1.5))
        axes.plot([0.0, 1.0], [1.0, 0.0])
        try:
            with pytest.raises(ValueError):
                theme.save_webp(figure, tmp_path / "bad.webp", dpi=0)
        finally:
            plt.close(figure)
