"""The 2x2 video: past frames, generated future, language, action chunk."""

from __future__ import annotations

from collections.abc import Iterator

from PIL import Image, ImageDraw

from Halo_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Halo_VLA.visualization.rollout.hand_path_view import HandPathView
from Halo_VLA.visualization.rollout.panel import Panel
from Halo_VLA.visualization.rollout.replan import Replan
from Halo_VLA.visualization.rollout.run_label import RunLabel
from Halo_VLA.visualization.showcase import palette as color
from Halo_VLA.visualization.showcase.fonts import get_font
from Halo_VLA.visualization.rollout.frame_stage import FrameStage

WIDTH, HEIGHT = 1280, 960
BOXES = {  # left, top, right, bottom
    "past": (16, 72, 632, 508),
    "future": (648, 72, 1264, 508),
    "language": (16, 524, 632, 944),
    "actions": (648, 524, 1264, 944),
}


class ModelViewFilm:
    """What the policy sees, imagines, says and does, step by step.

    Args:
        recording: an episode recorded with ``imagine=True``.
        hand_view: draws the action chunk panel.
        label: model and simulator names for the top right corner.
        frame_stride: steps between two input (and two generated) frames.
        fps: simulator steps per second.
    """

    def __init__(
        self,
        recording: EpisodeRecording,
        hand_view: HandPathView,
        label: RunLabel,
        *,
        frame_stride: int = 5,
        fps: int = 15,
    ) -> None:
        self.recording, self.frame_stride, self.fps = recording, frame_stride, fps
        self.label, self.hand_view = label, hand_view

    def frames(self, every: int = 2) -> Iterator[tuple[Image.Image, int]]:
        """``(picture, milliseconds)`` playing input and generated frames one at a time."""
        last = len(self.recording.frames) - 1
        for step in range(0, last, every):
            replan = self.recording.replan_at(min(step, len(self.recording.frames) - 2))
            count = max(len(replan.future), 1)
            duration = max(90, int(1000 * every / self.fps / count))
            for future_index in range(count):
                yield self._picture(step, replan, future_index=future_index), duration
        final_step = min(last, len(self.recording.frames) - 2) if last > 0 else 0
        final_replan = self.recording.replan_at(final_step)
        yield self._picture(
            last,
            final_replan,
            future_index=max(len(final_replan.future) - 1, 0),
            finished=True,
        ), 2500

    def _picture(
        self,
        step: int,
        replan: Replan,
        *,
        future_index: int = 0,
        finished: bool = False,
    ) -> Image.Image:
        picture = Image.new("RGB", (WIDTH, HEIGHT), color.PAGE)
        self._header(picture, step, finished)
        self._past(Panel(picture, BOXES["past"]), step)
        self._future(Panel(picture, BOXES["future"]), replan, future_index)
        self._language(Panel(picture, BOXES["language"]), replan)
        self._actions(Panel(picture, BOXES["actions"]), replan, step)
        return picture

    def _header(self, picture: Image.Image, step: int, finished: bool) -> None:
        draw = ImageDraw.Draw(picture)
        draw.text((20, 18), "Policy rollout", color.INK, get_font(26, bold=True))
        draw.text(
            (240, 27),
            f"{self.recording.task}  ·  step {step}/{len(self.recording.frames) - 1}"
            f"  ·  {step / self.fps:.1f} s",
            color.HEADING,
            get_font(16),
        )
        self.label.draw(picture)
        if finished:
            ok = self.recording.success
            fill = color.GREEN.strong if ok else (220, 38, 38)
            draw.rounded_rectangle((770, 16, 930, 56), 20, fill)
            draw.text(
                (850, 36),
                "SUCCESS" if ok else "FAILED",
                color.WHITE,
                get_font(19, bold=True),
                anchor="mm",
            )

    def _past(self, panel: Panel, step: int) -> None:
        panel.card("1  PAST FRAMES", color.VIDEO, "the model's input · video playback")
        stage = FrameStage(panel, color.VIDEO, x=18, y=62, width=580, height=270)
        frames = self.recording.frames
        index = min(max(step, 0), len(frames) - 1)
        stage.show(
            frames[index],
            label=f"t · step {index}",
            sublabel=f"input frame {index + 1} of {len(frames)}",
            progress=(index + 1) / max(len(frames), 1),
        )

    def _future(self, panel: Panel, replan: Replan, future_index: int) -> None:
        count = max(len(replan.future), 1)
        index = min(max(future_index, 0), count - 1)
        panel.card("2  FUTURE FRAMES", color.FUTURE, f"generated at the last look · frame {index + 1} of {count}")
        ahead = (index + 1) * self.frame_stride
        progress = (index + 1) / count

        generated = FrameStage(panel, color.FUTURE, x=18, y=70, width=260, height=260)
        generated.show(
            replan.future[index] if index < len(replan.future) else None,
            label="generated by the model",
            sublabel=f"+{ahead} steps ({ahead / self.fps:.1f} s)",
            progress=progress if index < len(replan.future) else 0.0,
            empty="no imagined frames",
        )

        truth = FrameStage(panel, color.NEUTRAL, x=326, y=70, width=260, height=260)
        actual = replan.step + ahead
        truth.show(
            self.recording.frames[actual] if actual < len(self.recording.frames) else None,
            label="what the simulator really showed",
            sublabel=f"+{ahead} steps ({ahead / self.fps:.1f} s)",
            progress=progress if actual < len(self.recording.frames) else 0.0,
            empty="episode over",
        )

    def _language(self, panel: Panel, replan: Replan) -> None:
        panel.card("3  LANGUAGE", color.TEXT, "input and output")
        panel.text(18, 62, "INPUT", 13, color.SOFT, bold=True)
        panel.draw.rounded_rectangle(
            (panel.left + 18, panel.top + 84, panel.right - 18, panel.top + 220),
            12,
            color.TEXT.tint,
        )
        panel.paragraph(
            32,
            96,
            f"[3 images] [robot state]\nTask: {self.recording.instruction}\n"
            "Predict the robot motion and describe the next action.",
            550,
        )
        panel.text(18, 240, "OUTPUT, written by the model", 13, color.SOFT, bold=True)
        panel.draw.rounded_rectangle(
            (panel.left + 18, panel.top + 262, panel.right - 18, panel.bottom - 18),
            12,
            color.CARD,
            color.TEXT.strong,
            2,
        )
        panel.paragraph(32, 278, replan.reply, 550, size=18)

    def _actions(self, panel: Panel, replan: Replan, step: int) -> None:
        count = len(replan.chunk)
        panel.card("4  ACTION CHUNK", color.ACTION, f"next {count} commands: prediction vs expert")
        self.hand_view.draw(panel, replan, step)
        legend = (
            (18, "● prediction", color.ACTION.strong),
            (150, "● ground truth (scripted expert)", color.GREEN.strong),
            (420, "○ end of the path", color.HEADING),
        )
        for x, words, fill in legend:
            panel.text(x, 402, words, 13, fill, bold=True)
