"""The encoders: each input becomes tokens of the decoder's width."""

from __future__ import annotations

from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.canvas import Canvas
from Navik_VLA.visualization.showcase.decoder_info import DecoderInfo
from Navik_VLA.visualization.showcase.frame_state import OBSERVE, FrameState
from Navik_VLA.visualization.showcase.token_layout import TokenLayout as At


class EncoderColumn:
    """Vision/lifting pipeline, state/kinematics encoder, and token embedding."""

    def __init__(self, info: DecoderInfo | None = None) -> None:
        self.info = info or DecoderInfo()

    def _cards(self) -> tuple[tuple[tuple[str, ...], color.Signal, float, float], ...]:
        state_lines = ("State + FK", "kinematics") if self.info.depth_action_consistency else ("State", "encoder")
        token_lines = ("Tokens", "+ <act_*>") if self.info.use_action_tokens else ("Token", "embedding")
        return (
            (self.info.vision_card_lines, color.VIDEO, At.IMAGE_ROW - 54, 108),
            (state_lines, color.STATE, At.STATE_ROW - 37, 74),
            (token_lines, color.TEXT, At.WORD_ROW - 37, At.ACTION_ROW - At.WORD_ROW + 74),
        )

    def draw(self, canvas: Canvas, state: FrameState) -> None:
        """Draw the three input encoder cards."""
        for lines, signal, top, height in self._cards():
            if state.phase == OBSERVE:
                canvas.glow(At.ENCODER_X, top, At.ENCODER_WIDTH, height, signal, radius=14)
            canvas.card(At.ENCODER_X, top, At.ENCODER_WIDTH, height, radius=14, fill=signal.tint, outline=signal.strong)
            middle, centre = At.ENCODER_X + At.ENCODER_WIDTH / 2, top + height / 2
            spacing = 22 if len(lines) >= 3 else 24
            start_y = centre - spacing * (len(lines) - 1) / 2
            for row, text in enumerate(lines):
                size = 14 if (len(lines) >= 3 and row == 2) else 16 if len(lines) >= 3 else 17
                canvas.text(middle, start_y + row * spacing, text, size, signal.strong, bold=(row < 2), anchor="mm")
