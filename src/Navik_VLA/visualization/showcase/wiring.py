"""The wires of the diagram, following the model's forward pass."""

from __future__ import annotations

from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.canvas import Canvas, curve
from Navik_VLA.visualization.showcase.decoder_info import DecoderInfo
from Navik_VLA.visualization.showcase.frame_state import ACT, IMAGINE, OBSERVE, WRITE, FrameState
from Navik_VLA.visualization.showcase.prediction import ShowcasePrediction
from Navik_VLA.visualization.showcase.token_layout import TokenLayout as At


class Wiring:
    """Draws every connection; a wire in use is solid and carries a moving dot."""

    def __init__(self, info: DecoderInfo | None = None) -> None:
        self.info = info or DecoderInfo()

    def draw(self, canvas: Canvas, moment: ShowcasePrediction, state: FrameState) -> None:
        """Draw the wires of this moment."""
        encoder_right = At.ENCODER_X + At.ENCODER_WIDTH
        decoder_right = At.DECODER_X + At.DECODER_WIDTH - 12
        head_right = At.HEAD_X + At.HEAD_WIDTH
        head_mid = At.HEAD_X + At.HEAD_WIDTH / 2
        observing, imagining, acting = state.phase == OBSERVE, state.phase == IMAGINE, state.phase == ACT
        # 1. Inputs -> encoders -> token rows of the decoder.
        wires = [
            ((At.LEFT_EDGE, At.PICTURE_Y), (At.ENCODER_X, At.IMAGE_ROW), color.VIDEO, observing),
            ((At.LEFT_EDGE, At.STATE_PANEL_Y), (At.ENCODER_X, At.STATE_ROW), color.STATE, observing),
            ((At.LEFT_EDGE, At.INSTRUCTION_Y), (At.ENCODER_X, At.WORD_ROW + 55), color.TEXT, observing),
            ((encoder_right, At.IMAGE_ROW), (At.DECODER_X + 12, At.IMAGE_ROW), color.VIDEO, observing),
            ((encoder_right, At.STATE_ROW), (At.DECODER_X + 12, At.STATE_ROW), color.STATE, observing),
            ((encoder_right, At.WORD_ROW), (At.DECODER_X + 12, At.WORD_ROW), color.TEXT, observing),
        ]
        if moment.future:
            wires.append(((encoder_right, At.FRAME_ROW), (At.DECODER_X + 12, At.FRAME_ROW), color.FUTURE, observing))
        if moment.true_actions is not None:
            wires.append(((encoder_right, At.ACTION_ROW), (At.DECODER_X + 12, At.ACTION_ROW), color.ACTION, observing))
        # 2. Decoder outputs -> heads.
        writing = state.phase == WRITE
        language = At.LANGUAGE_Y + At.LANGUAGE_HEIGHT / 2
        wires.append(((decoder_right, At.WORD_ROW), (At.HEAD_X, language), color.TEXT, writing))
        wires.append(((head_right, language), (At.RIGHT_EDGE, At.REPLY_Y), color.TEXT, writing))
        if moment.future:
            wires.append(((decoder_right, At.IMAGE_ROW), (At.HEAD_X, At.WORLD_Y + 110), color.VIDEO, imagining))
            wires.append(((decoder_right, At.FRAME_ROW), (At.HEAD_X, At.WORLD_Y + 230), color.FUTURE, imagining))
            wires.append(((head_right, At.PICTURE_Y), (At.RIGHT_EDGE, At.PICTURE_Y), color.FUTURE, imagining))
        if moment.true_actions is not None:
            wires.append(((decoder_right, At.ACTION_ROW), (At.HEAD_X, At.ACTION_ROW), color.ACTION, acting))
            wires.append(((head_right, At.ACTION_ROW), (At.RIGHT_EDGE, At.CHART_Y), color.ACTION, acting))
        for start, end, signal, active in wires:
            self._wire(canvas, curve(start, end), signal, active, state.flow)
        # 2b. Depth-action FK consistency bridge OR Dual-System <ACT> bridge.
        if self.info.depth_action_consistency and moment.future and moment.true_actions is not None:
            edge = At.HEAD_X - 14
            path_from_world = (
                self._straight((At.HEAD_X, At.WORLD_Y + At.WORLD_HEIGHT - 16), (edge, At.WORLD_Y + At.WORLD_HEIGHT - 16))
                + self._straight((edge, At.WORLD_Y + At.WORLD_HEIGHT - 16), (edge, 718))
                + self._straight((edge, 718), (At.HEAD_X, 718))
            )
            self._wire(canvas, path_from_world, color.GREEN, imagining or acting, state.flow)
            path_to_action = self._straight((head_mid, 770), (head_mid, At.ACTION_Y))
            self._wire(canvas, path_to_action, color.GREEN, acting, state.flow)
        elif self.info.kind == "dual_system" and moment.true_actions is not None:
            self._wire(canvas, self._straight((decoder_right, At.ACTION_ROW), (At.HEAD_X, 714)), color.ACTION, acting, state.flow)
            self._wire(canvas, self._straight((head_mid, 762), (head_mid, At.ACTION_Y)), color.ACTION, acting, state.flow)
        # 3. The frame before: the newest observed picture, then each predicted one, goes to the DiT.
        if moment.future:
            middle = At.HEAD_X + At.HEAD_WIDTH / 2
            y = At.PREVIOUS_FRAME_Y
            path = (self._straight((At.LEFT_EDGE - 6, 112), (At.LEFT_EDGE + 24, y))
                    + self._straight((At.LEFT_EDGE + 24, y), (middle, y))
                    + self._straight((middle, y), (middle, At.WORLD_Y)))
            self._wire(canvas, path, color.GREEN, imagining, state.flow)
            canvas.text(At.DECODER_X - 14, y - 4, "previous frame", 12, color.GREEN.strong, bold=True, anchor="rd")

    @staticmethod
    def _straight(start, end, samples: int = 30) -> list[tuple[float, float]]:
        return [(start[0] + (end[0] - start[0]) * i / samples, start[1] + (end[1] - start[1]) * i / samples)
                for i in range(samples + 1)]

    @staticmethod
    def _wire(canvas, path, signal, active, flow) -> None:
        canvas.line(path, signal.strong if active else signal.pale, 4)
        if active:
            spot = path[int(flow * (len(path) - 1))]
            canvas.dot(*spot, 9, signal.pale)
            canvas.dot(*spot, 6, signal.strong)
