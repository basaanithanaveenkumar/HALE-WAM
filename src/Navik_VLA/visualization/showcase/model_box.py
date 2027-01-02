"""The middle: HALE-WAM as encoders, one multimodal transformer and its heads."""

from __future__ import annotations

from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.canvas import Canvas
from Navik_VLA.visualization.showcase.decoder_block import DecoderBlock
from Navik_VLA.visualization.showcase.encoder_column import EncoderColumn
from Navik_VLA.visualization.showcase.episode import Episode
from Navik_VLA.visualization.showcase.frame_state import FrameState
from Navik_VLA.visualization.showcase.head_column import HeadColumn
from Navik_VLA.visualization.showcase.prediction import ShowcasePrediction
from Navik_VLA.visualization.showcase.token_layout import TokenLayout as At
from Navik_VLA.visualization.showcase.wiring import Wiring


class ModelBox:
    """The model card and everything inside it, plus the wires to the outer columns.

    Args:
        episode: the moments being animated; its ``decoder`` names the middle block.
    """

    def __init__(self, episode: Episode) -> None:
        self.info = episode.decoder
        self.encoders = EncoderColumn(self.info)
        self.decoder = DecoderBlock(self.info)
        self.heads = HeadColumn(self.info)
        self.wiring = Wiring(self.info)

    def draw(self, canvas: Canvas, moment: ShowcasePrediction, state: FrameState) -> None:
        """Draw the middle part."""
        canvas.card(At.X, At.Y, At.WIDTH, At.HEIGHT + 6, radius=28)
        canvas.gradient(At.X, At.Y, At.WIDTH, At.TITLE_HEIGHT, color.MODEL_START, color.MODEL_END, radius=28,
                        round_bottom=False)
        canvas.text(At.X + At.WIDTH / 2, At.Y + 36, "HALE-WAM", 36, color.WHITE, bold=True, anchor="mm")
        canvas.text(At.X + At.WIDTH / 2, At.Y + 72, self.info.banner_subtitle, 15, color.WHITE, anchor="mm")
        self.encoders.draw(canvas, state)
        self.decoder.draw(canvas, moment, state)
        self.heads.draw(canvas, moment, state)
        self.wiring.draw(canvas, moment, state)
