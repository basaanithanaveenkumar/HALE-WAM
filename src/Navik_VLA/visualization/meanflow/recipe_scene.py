"""Scene 3: how MeanFlow is trained, as the numbered steps of ``MeanFlow.loss``."""

from __future__ import annotations

from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.canvas import Canvas


class RecipeScene:
    """The training algorithm, one card lighting up after another."""

    STEPS = (
        ("1", "Draw noise x0 and two times r <= t", "most samples use r = t, which is plain flow matching", color.VIDEO),
        ("2", "Mix:  z_r = (1 - r) x0 + r x1", "a point on the straight line from noise to the data x1", color.TEXT),
        ("3", "Velocity of that line:  v = x1 - x0", "known exactly during training", color.STATE),
        ("4", "Ask the network for u(z_r, r, t)", "its guess of the average velocity over [r, t]", color.FUTURE),
        ("5", "Target:  v + (t - r) du/dr", "du/dr is one Jacobian-vector product along (v, 1, 0); no gradient", color.ACTION),
        ("6", "Squared error between 4 and 5", "large errors are down-weighted", color.GREEN),
    )

    def frames(self):
        """``(canvas, milliseconds)`` of the scene."""
        for lit in range(len(self.STEPS)):
            yield self._draw(lit), 1500
        yield self._draw(len(self.STEPS)), 4000

    def _draw(self, lit: int) -> Canvas:
        canvas = Canvas(1840, 1004)
        canvas.text(920, 56, "How MeanFlow is trained", 40, color.INK, bold=True, anchor="mm")
        for number, (label, title, detail, signal) in enumerate(self.STEPS):
            y = 120 + number * 138
            active = number == lit
            if number > lit:
                canvas.card(260, y, 1320, 112, radius=20)
                canvas.dot(320, y + 56, 28, signal.pale)
                canvas.text(320, y + 56, label, 26, color.WHITE, bold=True, anchor="mm")
                canvas.text(380, y + 56, title, 28, color.SOFT, anchor="lm")
                continue
            if active:
                canvas.glow(260, y, 1320, 112, signal, radius=20)
            canvas.card(260, y, 1320, 112, radius=20, fill=signal.tint, outline=signal.strong)
            canvas.dot(320, y + 56, 28, signal.strong)
            canvas.text(320, y + 56, label, 26, color.WHITE, bold=True, anchor="mm")
            canvas.text(380, y + 36, title, 29, color.INK, bold=True, anchor="lm")
            canvas.text(380, y + 80, detail, 21, color.HEADING, anchor="lm")
        canvas.text(920, 975, "Navik_VLA/models/visual_prediction/mean_flow.py", 17, color.SOFT, anchor="mm")
        return canvas
