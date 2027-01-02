"""The multimodal transformer: one causal sequence of image, state, word and query tokens."""

from __future__ import annotations

from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.canvas import Canvas
from Navik_VLA.visualization.showcase.decoder_info import DecoderInfo
from Navik_VLA.visualization.showcase.frame_state import DECODE, FrameState
from Navik_VLA.visualization.showcase.prediction import ShowcasePrediction
from Navik_VLA.visualization.showcase.token_layout import TokenLayout as At


class DecoderBlock:
    """The decoder with its token rows in sequence order.

    The two query tokens are inputs of the decoder, placed after everything they must read. Their
    output states condition the heads.

    Args:
        info: what the model's decoder is.
    """

    SQUARE, GAP = 22, 7

    def __init__(self, info: DecoderInfo) -> None:
        self.info = info

    def rows(self, moment: ShowcasePrediction) -> list[tuple]:
        """``(centre, title, signal, tokens, expert)`` of every row this moment has."""
        if self.info.is_triplane:
            image_title = "tri-plane tokens (xy, xz, yz)"
        elif self.info.kind == "omni":
            image_title = "omni BEV tokens (lifted)" if self.info.omni_pre_projector_lift else "omni native vision tokens"
        elif self.info.has_lifting:
            image_title = f"lifted 3-D tokens ({self.info.lifting_type})"
        else:
            image_title = "image tokens"

        state_title = "state + FK pose" if self.info.depth_action_consistency else "state token"
        word_title = "words: instruction + <act_*>" if self.info.use_action_tokens else "words: instruction, reply"
        future_title = (
            "future geometry queries"
            if self.info.depth_action_consistency or len(self.info.world_model_targets) > 1
            else "future-frame queries"
        )
        action_title = "<ACT> latent -> System 1" if self.info.kind == "dual_system" else "action query"

        rows = [
            (At.IMAGE_ROW, image_title, color.VIDEO, len(moment.context), "context"),
            (At.STATE_ROW, state_title, color.STATE, 1, "context"),
            (At.WORD_ROW, word_title, color.TEXT, 6, "context"),
        ]
        if moment.future:
            rows.append((At.FRAME_ROW, future_title, color.FUTURE, len(moment.future), "world"))
        if moment.true_actions is not None:
            rows.append((At.ACTION_ROW, action_title, color.ACTION, 1, "action"))
        return rows

    def draw(self, canvas: Canvas, moment: ShowcasePrediction, state: FrameState) -> None:
        """Draw the block."""
        x, width = At.DECODER_X, At.DECODER_WIDTH
        if state.phase == DECODE:
            canvas.glow(x, At.DECODER_Y, width, At.DECODER_HEIGHT, color.Signal(color.MODEL_START, (205, 202, 250), color.CARD))
        canvas.card(x, At.DECODER_Y, width, At.DECODER_HEIGHT, radius=20, outline=color.MODEL_START, line=3)
        canvas.gradient(x, At.DECODER_Y, width, At.DECODER_HEADER, color.MODEL_START, color.MODEL_END, radius=20,
                        round_bottom=False)
        canvas.text(x + width / 2, At.DECODER_Y + 28, self.info.title, 19, color.WHITE, bold=True, anchor="mm")
        canvas.text(x + width / 2, At.DECODER_Y + 54, self.info.detail, 13, color.WHITE, anchor="mm")
        between = (At.IMAGE_ROW + At.STATE_ROW) / 2
        canvas.text(x + 26, between - 10, "one causal sequence:", 14, color.HEADING, bold=True, anchor="lm")
        canvas.text(x + 26, between + 12, "each token reads those above", 14, color.HEADING, anchor="lm")

        rows = self.rows(moment)
        reached = state.decoded * len(rows)  # rows processed so far, fractional
        for number, (centre, title, signal, tokens, expert) in enumerate(rows):
            arrived = state.inputs >= (number + 1) / len(rows) or state.decoded > 0
            self._row(canvas, centre, title, signal, tokens, arrived)
            if self.info.kind == "mot":
                self._expert(canvas, centre, expert)
            if state.phase == DECODE and number <= reached < number + 1:
                canvas.box(x + 8, centre - At.ROW_HEIGHT / 2 - 3, width - 16, At.ROW_HEIGHT + 6, radius=15,
                           outline=color.MODEL_END, line=4)
                self._attention(canvas, [row[0] for row in rows[:number]], centre, state.flow)

    def _row(self, canvas, centre, title, signal, tokens, arrived) -> None:
        x, top = At.DECODER_X + 12, centre - At.ROW_HEIGHT / 2
        canvas.box(x, top, At.DECODER_WIDTH - 24, At.ROW_HEIGHT, radius=13, fill=signal.tint, outline=signal.pale)
        canvas.text(x + 14, top + 10, title, 15, color.INK, bold=True)
        for number in range(tokens):
            canvas.box(x + 14 + number * (self.SQUARE + self.GAP), top + 38, self.SQUARE, self.SQUARE, radius=6,
                       fill=signal.strong if arrived else signal.pale)

    def _expert(self, canvas, centre, expert) -> None:
        """Which expert owns the row, in a Mixture of Transformers."""
        signal = {"context": color.VIDEO, "world": color.FUTURE, "action": color.ACTION}[expert]
        right = At.DECODER_X + At.DECODER_WIDTH - 18
        width = canvas.width_of(expert, 11, bold=True) + 30
        canvas.chip(right - width, centre - At.ROW_HEIGHT / 2 + 40, expert, signal.strong, size=11)

    def _attention(self, canvas, earlier: list[float], centre: float, flow: float) -> None:
        """Arcs in the right margin from the rows above into the row being processed."""
        start = At.DECODER_X + At.DECODER_WIDTH - 88  # clear of the token squares
        end = centre + 12
        for source in earlier:
            bulge = 22 + (end - source) * 0.095  # farther rows swing wider, so the arcs stay apart
            steps = [i / 30 for i in range(31)]
            path = [(start + bulge * 4 * s * (1 - s), source + 12 + (end - source - 12) * s) for s in steps]
            canvas.line(path, color.MODEL_START, 2.5)
            canvas.dot(*path[0], 3.5, color.MODEL_START)
            canvas.dot(*path[int(flow * 30)], 4.5, color.MODEL_END)
        if earlier:
            canvas.arrow((start + 12, end), (start - 6, end), color.MODEL_START, 2.5)
