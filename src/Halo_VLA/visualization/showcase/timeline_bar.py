"""The bottom strip: which step is running, what it means, and where the moment sits in the episode."""

from __future__ import annotations

from Halo_VLA.visualization.showcase import palette as color
from Halo_VLA.visualization.showcase.canvas import Canvas
from Halo_VLA.visualization.showcase.episode import Episode
from Halo_VLA.visualization.showcase.frame_state import PHASES, FrameState
from Halo_VLA.visualization.showcase.prediction import ShowcasePrediction


class TimelineBar:
    """Numbered phase chips, a plain-words caption and, for a timed episode, a "now" marker.

    Args:
        episode: the moments being animated.
    """

    CENTER = 920
    LEFT, RIGHT = 420, 1420
    SIGNALS = (color.VIDEO, color.Signal(color.MODEL_START, (205, 202, 250), (240, 239, 255)), color.TEXT,
               color.FUTURE, color.ACTION)

    def __init__(self, episode: Episode) -> None:
        self.episode = episode

    def caption(self, moment: ShowcasePrediction, state: FrameState) -> str:
        """What is happening, in one sentence."""
        steps = len(moment.true_actions) if moment.true_actions is not None else 0
        frames = "camera frames" if self.episode.history_seconds is not None or moment.future else "camera views"
        info = self.episode.decoder
        if info.kind == "omni":
            observe_note = (
                f"{len(moment.context)} {frames} pass through Omni vision_tower -> {info.lifting_type} -> projector"
                if info.omni_pre_projector_lift
                else f"{len(moment.context)} {frames} enter LFM3-Omni vision_tower -> native projector (no lifting)"
            )
        elif info.is_triplane:
            observe_note = f"{len(moment.context)} {frames} lift into xy/xz/yz tri-planes via 3 trainable projectors"
        elif info.has_lifting:
            observe_note = f"{len(moment.context)} {frames} lift into 3-D BEV tokens via {info.lifting_type}"
        else:
            observe_note = f"{len(moment.context)} {frames}, the robot state and the instruction become tokens"

        act_note = (
            f"FK depth-action consistency aligns predicted depth and the {steps}-step action chunk"
            if info.depth_action_consistency
            else f"System 1 ({info.dual_system_policy}) rolls out {steps} actions from the <ACT> latent"
            if info.kind == "dual_system"
            else f"The action query's output drives the flow-matching head: the next {steps} robot commands"
        )
        return (
            observe_note,
            f"{info.title} reads the causal sequence: each token attends to the ones above",
            "The language head writes the reply" + (" + <act_*> tokens" if info.use_action_tokens else ", word by word"),
            f"The DiT paints each future frame in {moment.num_steps} MeanFlow steps, starting from the frame before",
            act_note,
        )[state.phase]

    def sampling_steps(self, moment: ShowcasePrediction) -> str:
        """How many network steps produce each output."""
        info = self.episode.decoder
        frames = (f"{len(moment.future)} future frames, MeanFlow {moment.num_steps} steps each" if moment.future
                  else "no future frames")
        extra = "  ·  FK depth-action warp ON" if info.depth_action_consistency else ""
        actions = f"action chunk, flow matching {info.action_steps} steps"
        return f"sampling:  {frames}  \u00b7  {actions}{extra}"

    def draw(self, canvas: Canvas, moment: ShowcasePrediction, state: FrameState) -> None:
        """Draw the strip."""
        names = [f"{number + 1}  {name}" for number, name in enumerate(PHASES)]
        widths = [canvas.width_of(name, 18, bold=True) + 30 for name in names]
        x = self.CENTER - (sum(widths) + 44 * (len(names) - 1)) / 2
        for number, name in enumerate(names):
            active = number == state.phase
            signal = self.SIGNALS[number]
            canvas.chip(x, 1030, name, signal.strong if active else signal.tint, size=18,
                        ink=color.WHITE if active else signal.strong)
            x += widths[number] + 44
            if number < len(names) - 1:
                canvas.arrow((x - 36, 1048), (x - 8, 1048), color.SOFT, 2)
        canvas.text(self.CENTER, 1096, self.caption(moment, state), 21, self.SIGNALS[state.phase].strong, bold=True,
                    anchor="mm")
        canvas.text(self.CENTER, 1192, moment.footnote, 15, color.SOFT, anchor="mm")
        canvas.text(self.CENTER, 1218, self.sampling_steps(moment), 14, color.SOFT, anchor="mm")
        if self.episode.duration is None or moment.seconds is None:
            return
        left, right, y = self.LEFT, self.RIGHT, 1148
        place = lambda t: left + (right - left) * min(max(t / self.episode.duration, 0.0), 1.0)  # noqa: E731
        canvas.box(left, y - 5, right - left, 10, radius=5, fill=color.RULE)
        anchor = place(moment.seconds)
        past = place(moment.seconds - (self.episode.history_seconds or 0))
        ahead = place(moment.seconds + (self.episode.future_seconds or 0))
        canvas.box(past, y - 8, max(anchor - past, 4), 16, radius=5, fill=color.VIDEO.strong)
        canvas.box(anchor, y - 8, max(ahead - anchor, 4), 16, radius=5, fill=color.FUTURE.strong)
        canvas.line([(anchor, y - 18), (anchor, y + 14)], color.INK, 3)
        canvas.text(anchor, y - 20, "now", 14, color.INK, bold=True, anchor="md")
        for second in range(int(self.episode.duration) + 1):
            canvas.line([(place(second), y + 10), (place(second), y + 15)], color.SOFT, 1.5)
            if second % 2 == 0:
                canvas.text(place(second), y + 19, f"{second} s", 13, color.SOFT, anchor="ma")
        canvas.text(left - 16, y, "the episode", 15, color.HEADING, bold=True, anchor="rm")
