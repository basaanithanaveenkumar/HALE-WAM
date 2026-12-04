"""The heads: each reads the decoder's output at its own tokens."""

from __future__ import annotations

from Halo_VLA.visualization.showcase import palette as color
from Halo_VLA.visualization.showcase.canvas import Canvas
from Halo_VLA.visualization.showcase.decoder_info import DecoderInfo
from Halo_VLA.visualization.showcase.frame_state import ACT, IMAGINE, WRITE, FrameState
from Halo_VLA.visualization.showcase.prediction import ShowcasePrediction
from Halo_VLA.visualization.showcase.token_layout import TokenLayout as At


class HeadColumn:
    """The world model, the language head and the action head.

    Args:
        info: what the model's decoder is (carries the action head's step count).
    """

    def __init__(self, info: DecoderInfo) -> None:
        self.info = info

    def draw(self, canvas: Canvas, moment: ShowcasePrediction, state: FrameState) -> None:
        """Draw the three heads."""
        world = ("DiT world", "model", f"MeanFlow, {moment.num_steps} steps") if moment.future else (
            "DiT world", "model", "no frames here")
        self._card(canvas, At.WORLD_Y, At.WORLD_HEIGHT, color.FUTURE, world, state.phase == IMAGINE, bool(moment.future))
        if moment.future:
            middle = At.HEAD_X + At.HEAD_WIDTH / 2
            for row, words in enumerate(("it is given:", "the frame query,", "the scene seen,", "the frame before")):
                canvas.text(middle, At.WORLD_Y + 152 + row * 26, words, 13, color.HEADING, bold=row == 0, anchor="mm")
        self._card(canvas, At.LANGUAGE_Y, At.LANGUAGE_HEIGHT, color.TEXT, ("Language head", "writes the reply"),
                   state.phase == WRITE, True)
        has_action = moment.true_actions is not None
        action = ("Action head", "flow matching", f"{self.info.action_steps} steps" if has_action else "no action asked")
        self._card(canvas, At.ACTION_Y, At.ACTION_HEIGHT, color.ACTION, action, state.phase == ACT, has_action)

    def _card(self, canvas, top, height, signal, lines, active, used) -> None:
        if active:
            canvas.glow(At.HEAD_X, top, At.HEAD_WIDTH, height, signal, radius=14)
        canvas.card(At.HEAD_X, top, At.HEAD_WIDTH, height, radius=14, fill=signal.tint if used else color.CARD,
                    outline=signal.strong if used else color.RULE)
        middle = At.HEAD_X + At.HEAD_WIDTH / 2
        titles, detail = lines[:-1], lines[-1]
        first = top + (30 if height > 150 else height / 2 - 12 * len(titles))
        for row, words in enumerate(titles):
            canvas.text(middle, first + row * 24, words, 17, signal.strong if used else color.SOFT, bold=True, anchor="mm")
        canvas.text(middle, first + len(titles) * 24 + 4, detail, 13, color.HEADING, anchor="mm")
