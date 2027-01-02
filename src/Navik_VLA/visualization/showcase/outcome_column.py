"""The right column: the imagined future and the action chunk."""

from __future__ import annotations

import numpy as np

from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.canvas import Canvas
from Navik_VLA.visualization.showcase.frame_state import ACT, IMAGINE, FrameState
from Navik_VLA.visualization.showcase.observation_column import heading
from Navik_VLA.visualization.showcase.episode import Episode
from Navik_VLA.visualization.showcase.prediction import ShowcasePrediction


class OutcomeColumn:
    """The predicted frames and the predicted action chunk.

    Args:
        episode: the moments being animated.
        dimensions: most action dimensions drawn.
    """

    X, WIDTH = 1306, 506
    CHART_TOP, CHART_HEIGHT = 770, 180
    HEADING_Y, LEGEND_Y = 682, 1010

    def __init__(self, episode: Episode, dimensions: int = 7) -> None:
        self.episode = episode
        # Which action values carry data is read from the dataset; the scale from what is drawn.
        recorded = [m.true_actions for m in episode.moments if m.true_actions is not None]
        predicted = [m.predicted_actions for m in episode.moments if m.predicted_actions is not None]
        self.dimensions: list[int] = []
        self.low, self.high = 0.0, 1.0
        if recorded:
            spread = np.ptp(np.concatenate(recorded), axis=0)  # [D]
            active = [int(d) for d in np.argsort(spread)[::-1] if spread[d] > 0]
            self.dimensions = sorted(active[:dimensions])
        if predicted and self.dimensions:
            values = np.concatenate(predicted)[:, self.dimensions]
            self.low, self.high = float(values.min()), float(values.max())

    def draw(self, canvas: Canvas, moment: ShowcasePrediction, state: FrameState) -> None:
        """Draw the column."""
        self._future(canvas, moment, state)
        self._actions(canvas, moment, state)

    def _future(self, canvas, moment, state) -> None:
        x, width, top = self.X, self.WIDTH, 106
        height = min(round(width / self.episode.aspect), 285)
        if not moment.future:
            heading(canvas, x, 18, "PREDICTED FUTURE", color.FUTURE, "this data records no future frames")
            canvas.card(x, top, width, height, radius=16, fill=color.FUTURE.tint, outline=color.FUTURE.pale)
            canvas.text(x + width / 2, top + height / 2, "nothing to predict here", 21, color.SOFT, anchor="mm")
            return
        heading(canvas, x, 18, "PREDICTED FUTURE", color.FUTURE, "frames HALE-WAM generates itself")
        if state.phase == IMAGINE:
            canvas.glow(x, top, width, height, color.FUTURE)
        if state.picture is None:
            canvas.card(x, top, width, height, radius=16, fill=color.FUTURE.tint, outline=color.FUTURE.pale)
            canvas.text(x + width / 2, top + height / 2, "not imagined yet", 21, color.FUTURE.strong, bold=True,
                        anchor="mm")
        else:
            canvas.picture(state.picture, x, top, width, height, radius=16)
            canvas.chip(x + 12, top + 12, state.future_label, color.FUTURE.strong, size=16)
        y = top + height + 26
        canvas.text(x, y, "now", 16, color.SOFT, anchor="lm")
        ahead = f"+{self.episode.future_seconds:.1f} s" if self.episode.future_seconds else "next"
        canvas.text(x + width, y, ahead, 16, color.SOFT, anchor="rm")
        start, end = x + 52, x + width - 68
        canvas.box(start, y - 5, end - start, 10, radius=5, fill=color.FUTURE.pale)
        if state.horizon > 0:
            canvas.box(start, y - 5, max(10, (end - start) * state.horizon), 10, radius=5, fill=color.FUTURE.strong)

    def _actions(self, canvas, moment, state) -> None:
        x, width, top, height = self.X, self.WIDTH, self.CHART_TOP, self.CHART_HEIGHT
        if moment.true_actions is None:
            heading(canvas, x, self.HEADING_Y, "ACTION CHUNK", color.ACTION, "this question asks for no action")
            return
        steps = len(moment.true_actions)
        heading(canvas, x, self.HEADING_Y, "ACTION CHUNK", color.ACTION, f"the next {steps} robot commands")
        if state.phase == ACT:
            canvas.glow(x, top - 16, width, height + 58, color.ACTION, radius=16)
        canvas.card(x, top - 16, width, height + 58, radius=16)
        left, inner = x + 16, width - 32
        span = max(self.high - self.low, 1e-6)

        def points(values: np.ndarray, count: int) -> list[tuple[float, float]]:
            at = np.linspace(0, count - 1, max((count - 1) * 8 + 1, 1))
            ys = np.interp(at, np.arange(count), values[:count])
            return [(left + inner * a / max(steps - 1, 1), top + height - height * (v - self.low) / span)
                    for a, v in zip(at, ys)]

        for number, dimension in enumerate(self.dimensions):
            shade = color.ACTION_SHADES[number % len(color.ACTION_SHADES)]
            if moment.predicted_actions is not None and state.revealed > 0:
                count = min(state.revealed, len(moment.predicted_actions))
                line = points(moment.predicted_actions[:, dimension], count)
                canvas.line(line, shade, 3.5)
                canvas.dot(*line[-1], 5, shade)
        canvas.line([(left, top + height + 10), (left + inner, top + height + 10)], color.RULE, 2)
        canvas.text(left, top + height + 18, "now", 15, color.SOFT)
        canvas.text(left + inner, top + height + 18, f"{steps - 1} steps ahead", 15, color.SOFT, anchor="ra")
        # What the lines are.
        canvas.line([(x, self.LEGEND_Y), (x + 36, self.LEGEND_Y)], color.ACTION.strong, 4)
        canvas.text(x + 46, self.LEGEND_Y, "predicted, one colour per command value", 15, color.HEADING, anchor="lm")
