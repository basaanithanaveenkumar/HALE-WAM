"""The heads: each reads the decoder's output at its own tokens."""

from __future__ import annotations

from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.canvas import Canvas
from Navik_VLA.visualization.showcase.decoder_info import DecoderInfo
from Navik_VLA.visualization.showcase.frame_state import ACT, IMAGINE, WRITE, FrameState
from Navik_VLA.visualization.showcase.prediction import ShowcasePrediction
from Navik_VLA.visualization.showcase.token_layout import TokenLayout as At


class HeadColumn:
    """The world model, the language head and the action head.

    Args:
        info: what the model's decoder is (carries the action head's step count).
    """

    def __init__(self, info: DecoderInfo) -> None:
        self.info = info

    def draw(self, canvas: Canvas, moment: ShowcasePrediction, state: FrameState) -> None:
        """Draw the three heads plus optional depth-consistency or <ACT> bridge cards."""
        targets = tuple(self.info.world_model_targets or ("rgb",))
        world = ("DiT world", "model", f"MeanFlow, {moment.num_steps} steps") if moment.future else (
            "DiT world", "model", "no frames here")
        self._card(canvas, At.WORLD_Y, At.WORLD_HEIGHT, color.FUTURE, world, state.phase == IMAGINE, bool(moment.future))
        if moment.future:
            middle = At.HEAD_X + At.HEAD_WIDTH / 2
            if self.info.depth_action_consistency or len(targets) > 1 or targets != ("rgb",):
                short = "+".join("norm" if t == "normal" else t for t in targets)
                canvas.text(middle, At.WORLD_Y + 116, f"targets: {short}", 11, color.FUTURE.strong, bold=True, anchor="mm")
            context_lines = ("it is given:", "the frame query,", "the scene seen,", "the frame before")
            for row, words in enumerate(context_lines):
                canvas.text(middle, At.WORLD_Y + 152 + row * 26, words, 13, color.HEADING, bold=row == 0, anchor="mm")

        lang_detail = "reply + <act_*> tokens" if self.info.use_action_tokens else "writes the reply"
        self._card(canvas, At.LANGUAGE_Y, At.LANGUAGE_HEIGHT, color.TEXT, ("Language head", lang_detail),
                   state.phase == WRITE, True)

        if self.info.depth_action_consistency:
            self._card(
                canvas,
                666,
                104,
                color.GREEN,
                ("Depth-Action", "Consistency", "SE(3) FK warp"),
                state.phase in (IMAGINE, ACT),
                True,
            )
        elif self.info.kind == "dual_system":
            self._card(
                canvas,
                666,
                96,
                color.ACTION,
                ("<ACT> Latent", "System 2 -> 1"),
                state.phase in (IMAGINE, ACT),
                True,
            )

        has_action = moment.true_actions is not None
        if self.info.kind == "dual_system":
            policy_label = self.info.dual_system_policy.replace("_", " ")
            action_title = ("System 1 Policy", policy_label)
            action_detail = f"{self.info.dual_system_async_steps}x async · {self.info.action_steps} steps"
        else:
            action_title = ("Action head", "flow matching")
            action_detail = f"{self.info.action_steps} steps" if has_action else "no action asked"
        self._card(canvas, At.ACTION_Y, At.ACTION_HEIGHT, color.ACTION, (*action_title, action_detail),
                   state.phase == ACT, has_action)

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
