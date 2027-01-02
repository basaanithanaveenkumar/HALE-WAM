"""One comparison as a picture, and as a film that adds one step count at a time."""

from __future__ import annotations

from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.canvas import Canvas
from Navik_VLA.visualization.stepcompare.step_sweep import StepSweep


class SweepScene:
    """Rows of pictures, one per method, with a column per step count and a closeness curve below.

    Args:
        sweep: what to show.
        note: where the pictures come from; shown at the bottom.
    """

    WIDTH, HEIGHT = 1840, 1040
    LEFT, SIDE, GAP = 380, 225, 17
    ROWS = (("FLOW MATCHING", "velocity at one instant", color.ACTION, 150),
            ("MEANFLOW", "average velocity per step", color.FUTURE, 440))
    PLOT_TOP, PLOT_BOTTOM = 775, 905

    def __init__(self, sweep: StepSweep, note: str) -> None:
        self.sweep, self.note = sweep, note
        scores = sweep.psnr_flow_matching + sweep.psnr_mean_flow
        self.low, self.high = min(scores) - 2, max(scores) + 2

    def frames(self):
        """``(canvas, milliseconds)``: the empty grid, each column appearing, then a long hold."""
        yield self.draw(0, False), 1500
        for shown in range(1, len(self.sweep.steps) + 1):
            yield self.draw(shown, False), 1600
        yield self.draw(len(self.sweep.steps), True), 6000

    def draw(self, shown: int, final: bool) -> Canvas:
        """The page with the first ``shown`` step counts filled in."""
        sweep = self.sweep
        canvas = Canvas(self.WIDTH, self.HEIGHT)
        canvas.text(920, 44, "Same network, same noise: flow matching against MeanFlow, by number of ODE steps",
                    34, color.INK, bold=True, anchor="mm")
        canvas.text(920, 82, f"task: {sweep.instruction}", 20, color.HEADING, anchor="mm")
        for column, steps in enumerate(sweep.steps):
            x = self._x(column)
            lit = column < shown
            canvas.chip(x + self.SIDE / 2, 100, f"{steps} step" + ("s" if steps > 1 else ""),
                        color.INK if lit else color.SOFT, size=17, centre=True)
        for name, hint, signal, top in self.ROWS:
            canvas.chip(150, top + 80, name, signal.strong, size=18, centre=True)
            canvas.text(150, top + 128, hint, 17, color.HEADING, anchor="mm")
            pictures = sweep.flow_matching if signal is color.ACTION else sweep.mean_flow
            scores = sweep.psnr_flow_matching if signal is color.ACTION else sweep.psnr_mean_flow
            for column in range(len(sweep.steps)):
                x = self._x(column)
                if column < shown:
                    canvas.card(x - 4, top - 4, self.SIDE + 8, self.SIDE + 8, radius=14, outline=signal.strong, line=3)
                    canvas.picture(pictures[column], x, top, self.SIDE, self.SIDE, radius=11)
                    canvas.chip(x + self.SIDE / 2, top + self.SIDE + 10, f"{scores[column]:.1f} dB", signal.strong,
                                size=15, centre=True)
                else:
                    canvas.box(x, top, self.SIDE, self.SIDE, radius=12, fill=signal.tint, outline=signal.pale)
        self._references(canvas)
        self._chart(canvas, shown)
        if final:
            canvas.text(920, 972, self._headline(), 24, color.INK, bold=True, anchor="mm")
        canvas.text(920, 1018, self.note, 16, color.SOFT, anchor="mm")
        return canvas

    def _x(self, column: int) -> float:
        return self.LEFT + column * (self.SIDE + self.GAP)

    def _references(self, canvas: Canvas) -> None:
        """Small tiles: what the model saw, what really happened, and the converged answer."""
        sweep = self.sweep
        tiles = (("last observed", sweep.observed, color.VIDEO), ("recorded next", sweep.truth, color.GREEN),
                 (f"{sweep.reference_steps}-step reference", sweep.reference, color.ACTION))
        for index, (label, picture, signal) in enumerate(tiles):
            x = 40 + index * 115
            canvas.card(x - 3, 745, 106, 106, radius=10, outline=signal.strong, line=2)
            canvas.picture(picture, x, 748, 100, 100, radius=8)
            canvas.text(x + 50, 868, label, 12 if index == 2 else 13, color.HEADING, anchor="mm")

    def _chart(self, canvas: Canvas, shown: int) -> None:
        """Closeness to the reference against steps; its columns line up with the pictures above."""
        sweep = self.sweep
        left, right = self._x(0) + self.SIDE / 2, self._x(len(sweep.steps) - 1) + self.SIDE / 2
        canvas.text(40, 905, "closeness to the", 16, color.HEADING, bold=True, anchor="lm")
        canvas.text(40, 927, f"{sweep.reference_steps}-step result (PSNR, dB)", 16, color.HEADING, bold=True, anchor="lm")
        for value in (self.low + 2, self.high - 2):
            y = self._y(value)
            canvas.line([(left - 40, y), (right + 40, y)], color.RULE, 1)
            canvas.text(left - 50, y, f"{value:.0f}", 14, color.SOFT, anchor="rm")
        for column, steps in enumerate(sweep.steps):
            canvas.text(self._x(column) + self.SIDE / 2, self.PLOT_BOTTOM + 28, str(steps), 15, color.SOFT, anchor="mm")
        for scores, signal in ((sweep.psnr_flow_matching, color.ACTION), (sweep.psnr_mean_flow, color.FUTURE)):
            points = [(self._x(c) + self.SIDE / 2, self._y(scores[c])) for c in range(shown)]
            if len(points) > 1:
                canvas.line(points, signal.strong, 4)
            for x, y in points:
                canvas.dot(x, y, 7, signal.strong)

    def _y(self, value: float) -> float:
        share = (value - self.low) / (self.high - self.low)
        return self.PLOT_BOTTOM - share * (self.PLOT_BOTTOM - self.PLOT_TOP)

    def _headline(self) -> str:
        """What the numbers say about the smallest step count, computed from them."""
        sweep = self.sweep
        first = sweep.steps[0]
        need = sweep.matching_steps(0)
        if need is None:
            verdict = f"Flow matching does not get there within {sweep.steps[-1]} steps."
        elif need == first:
            verdict = f"Flow matching is already that close at {first} step{'s' if first > 1 else ''}."
        else:
            verdict = f"Flow matching needs {need} steps to get that close."
        return (f"At {first} step{'s' if first > 1 else ''}: MeanFlow {sweep.psnr_mean_flow[0]:.1f} dB, "
                f"flow matching {sweep.psnr_flow_matching[0]:.1f} dB. {verdict}")
