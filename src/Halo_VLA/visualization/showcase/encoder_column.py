"""The encoders: each input becomes tokens of the decoder's width."""

from __future__ import annotations

from Halo_VLA.visualization.showcase import palette as color
from Halo_VLA.visualization.showcase.canvas import Canvas
from Halo_VLA.visualization.showcase.frame_state import OBSERVE, FrameState
from Halo_VLA.visualization.showcase.token_layout import TokenLayout as At


class EncoderColumn:
    """Vision encoder, state encoder and token embedding."""

    #: name, second line, signal, top, height
    CARDS = (
        ("ViT encoder", "+ projector", color.VIDEO, At.IMAGE_ROW - 50, 100),
        ("State", "encoder", color.STATE, At.STATE_ROW - 37, 74),
        ("Token", "embedding", color.TEXT, At.WORD_ROW - 37, At.ACTION_ROW - At.WORD_ROW + 74),
    )

    def draw(self, canvas: Canvas, state: FrameState) -> None:
        """Draw the three encoders."""
        for first, second, signal, top, height in self.CARDS:
            if state.phase == OBSERVE:
                canvas.glow(At.ENCODER_X, top, At.ENCODER_WIDTH, height, signal, radius=14)
            canvas.card(At.ENCODER_X, top, At.ENCODER_WIDTH, height, radius=14, fill=signal.tint, outline=signal.strong)
            middle, centre = At.ENCODER_X + At.ENCODER_WIDTH / 2, top + height / 2
            canvas.text(middle, centre - 12, first, 17, signal.strong, bold=True, anchor="mm")
            canvas.text(middle, centre + 12, second, 17, signal.strong, bold=True, anchor="mm")
