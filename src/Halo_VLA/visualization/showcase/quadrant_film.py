"""Default 4-quadrant (2x2) layout for training-time VLA/world-model samples."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from PIL import Image, ImageDraw

from Halo_VLA.visualization.rollout.model_view_film import BOXES, HEIGHT, WIDTH
from Halo_VLA.visualization.rollout.panel import Panel
from Halo_VLA.visualization.showcase import palette as color
from Halo_VLA.visualization.showcase.fonts import get_font
from Halo_VLA.visualization.showcase.prediction import ShowcasePrediction


class BatchQuadrantFilm:
    """Renders one :class:`ShowcasePrediction` in the 2x2 quadrant layout.

    Quadrants match :class:`~Halo_VLA.visualization.rollout.model_view_film.ModelViewFilm`:
    past context (top-left), imagined vs target future (top-right), prompt + reply
    (bottom-left), and predicted vs true action chunk (bottom-right).
    """

    def __init__(self, prediction: ShowcasePrediction, pace: float = 1.0) -> None:
        self.prediction = prediction
        self.pace = pace

    def frames(self) -> Iterator[tuple[Image.Image, int]]:
        """Yield ``(image, duration_ms)`` pairs across the MeanFlow sampling steps."""
        steps = self.prediction.num_steps
        if steps <= 0:
            yield self._render_step(0), int(3000 * self.pace)
            return
        for s in range(steps + 1):
            dur = int((2200 if s == steps else 550) * self.pace)
            yield self._render_step(s), dur

    def _render_step(self, sample_step: int) -> Image.Image:
        picture = Image.new("RGB", (WIDTH, HEIGHT), color.PAGE)
        draw = ImageDraw.Draw(picture)
        draw.text((20, 18), "HALE-WAM · 4-Quadrant View", color.INK, get_font(26, bold=True))
        draw.text((430, 27), self.prediction.footnote, color.HEADING, get_font(16))

        self._draw_past(Panel(picture, BOXES["past"]))
        self._draw_future(Panel(picture, BOXES["future"]), sample_step)
        self._draw_language(Panel(picture, BOXES["language"]))
        self._draw_actions(Panel(picture, BOXES["actions"]))
        return picture

    def _draw_past(self, panel: Panel) -> None:
        panel.card("1  PAST FRAMES", color.VIDEO, "observed context")
        ctx = self.prediction.context[:3]
        for i, frame in enumerate(ctx):
            panel.image(frame, 18 + i * 195, 76, 180, color.VIDEO.pale)
            panel.text(18 + i * 195, 266, f"ctx[{i}]", 13)
        if not ctx:
            panel.text(24, 96, "no context frames", 16, color.SOFT)

    def _draw_future(self, panel: Panel, sample_step: int) -> None:
        note = (
            f"MeanFlow step {sample_step}/{self.prediction.num_steps}"
            if self.prediction.sampling
            else "no world model"
        )
        panel.card("2  FUTURE FRAMES", color.FUTURE, note)
        pred_frames = [s[sample_step] for s in self.prediction.sampling[:5]]
        panel.text(18, 60, "predicted by MeanFlow DiT", 14, color.FUTURE.strong, bold=True)
        panel.text(18, 232, "ground truth future", 14, color.HEADING, bold=True)
        for i, frame in enumerate(pred_frames):
            x = 18 + i * 116
            panel.image(frame, x, 86, 108, color.FUTURE.strong)
        for i, frame in enumerate(self.prediction.future[:5]):
            panel.image(frame, 18 + i * 116, 258, 108, color.RULE)

    def _draw_language(self, panel: Panel) -> None:
        panel.card("3  LANGUAGE", color.TEXT, "instruction and output")
        panel.text(18, 60, "INSTRUCTION", 13, color.SOFT, bold=True)
        panel.paragraph(24, 86, self.prediction.instruction or "(none)", 560, size=15)
        panel.text(18, 224, "MODEL REPLY", 13, color.SOFT, bold=True)
        panel.paragraph(24, 250, self.prediction.predicted_answer or "(empty)", 560, size=16)

    def _draw_actions(self, panel: Panel) -> None:
        panel.card("4  ACTION CHUNK", color.ACTION, "predicted vs ground truth")
        pred = self.prediction.predicted_actions
        truth = self.prediction.true_actions
        if pred is None and truth is None:
            panel.text(24, 96, "no actions predicted", 16, color.SOFT)
            return
        plot = _action_chunk_plot(pred, truth)
        panel.picture.paste(plot, (panel.left + 16, panel.top + 56))


def _action_chunk_plot(pred: np.ndarray | None, truth: np.ndarray | None) -> Image.Image:
    """Small per-dimension trajectory chart drawn with Pillow for speed in training."""
    width, height = 584, 344
    canvas = Image.new("RGB", (width, height), color.CARD)
    draw = ImageDraw.Draw(canvas)
    ref = pred if pred is not None else truth
    assert ref is not None
    dims = min(3, ref.shape[1]) if ref.ndim == 2 else 1
    vals = [a[:, :dims] for a in (pred, truth) if a is not None]
    lo = min(float(v.min()) for v in vals)
    hi = max(float(v.max()) for v in vals)
    span = max(hi - lo, 1e-4)

    def to_xy(arr: np.ndarray, dim: int) -> list[tuple[int, int]]:
        t = arr.shape[0]
        pts = []
        for k in range(t):
            px = int(20 + (width - 40) * k / max(t - 1, 1))
            py = int(height - 32 - (height - 64) * (float(arr[k, dim]) - lo) / span)
            pts.append((px, py))
        return pts

    draw.rectangle((14, 14, width - 14, height - 24), outline=color.RULE, width=1)
    for d in range(dims):
        if truth is not None and truth.ndim == 2:
            draw.line(to_xy(truth, d), fill=(21, 128, 61), width=2)
        if pred is not None and pred.ndim == 2:
            draw.line(to_xy(pred, d), fill=(184, 29, 44), width=3)
    draw.text((20, height - 20), "red: predicted   green: truth   (first 3 action dims)", color.HEADING, get_font(12))
    return canvas
