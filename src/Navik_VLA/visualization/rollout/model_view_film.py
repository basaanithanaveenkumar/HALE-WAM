"""The 2x2 video: past frames, generated future, language, action chunk."""

from __future__ import annotations

from collections.abc import Iterator

from PIL import Image, ImageDraw

from Navik_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Navik_VLA.visualization.rollout.hand_path_view import HandPathView
from Navik_VLA.visualization.rollout.panel import Panel
from Navik_VLA.visualization.rollout.replan import Replan
from Navik_VLA.visualization.rollout.run_label import RunLabel
from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.fonts import get_font
from Navik_VLA.visualization.rollout.frame_stage import FrameStage

WIDTH, HEIGHT = 1680, 960
BOXES = {  # left, top, right, bottom
    "past": (16, 72, 700, 508),
    "future": (716, 72, 1664, 508),
    "language": (16, 524, 700, 944),
    "actions": (716, 524, 1664, 944),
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
        truth_label: str = "what the simulator really showed",
        gt_legend: str = "● ground truth (scripted expert)",
        history_horizon_seconds: float = 1.0,
        prediction_horizon_seconds: float = 3.0,
    ) -> None:
        self.recording, self.frame_stride, self.fps = recording, frame_stride, fps
        self.label, self.hand_view = label, hand_view
        self.truth_label = truth_label
        self.gt_legend = gt_legend
        self.history_horizon_seconds = float(history_horizon_seconds)
        self.prediction_horizon_seconds = float(prediction_horizon_seconds)

    def frames(self, every: int = 2) -> Iterator[tuple[Image.Image, int]]:
        """``(picture, milliseconds)`` with all 4 panels synchronized at a single uniform FPS."""
        last = len(self.recording.frames) - 1
        duration = max(40, int(1000 * every / max(self.fps, 1)))
        for step in range(0, last, every):
            replan = self.recording.replan_at(min(step, len(self.recording.frames) - 2))
            count = max(len(replan.future), 1)
            step_per_fut = max(1.0, (self.prediction_horizon_seconds * max(self.fps, 1)) / count)
            future_index = min(max(0, int((step - replan.step) / step_per_fut)), count - 1)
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
        panel.card(
            "1  PAST FRAMES",
            color.VIDEO,
            f"history -{self.history_horizon_seconds:.1f}s -> 0.0s · video @ {self.fps} Hz",
        )
        stage = FrameStage(panel, color.VIDEO, x=18, y=62, width=648, height=290)
        frames = self.recording.frames
        index = min(max(step, 0), len(frames) - 1)
        stage.show(
            frames[index],
            label=f"t · step {index} ({index / max(self.fps, 1):.2f}s)",
            sublabel=f"input frame {index + 1} of {len(frames)}",
            progress=(index + 1) / max(len(frames), 1),
        )

    def _future(self, panel: Panel, replan: Replan, future_index: int) -> None:
        count = max(len(replan.future), 1)
        index = min(max(future_index, 0), count - 1)
        ahead_s = self.prediction_horizon_seconds * (index + 1) / count
        ahead = max(1, int(round(ahead_s * self.fps)))
        panel.card(
            "2  FUTURE FRAMES",
            color.FUTURE,
            f"horizon +{self.prediction_horizon_seconds:.1f}s · frame {index + 1} of {count} (+{ahead_s:.2f}s)",
        )
        progress = (index + 1) / count
        actual = replan.step + ahead
        has_depth = bool(replan.future_depth)

        if has_depth:
            tile_w, tile_h = 280, 280
            gen_rgb = FrameStage(panel, color.FUTURE, x=18, y=68, width=tile_w, height=tile_h)
            gen_rgb.show(
                replan.future[index] if index < len(replan.future) else None,
                label="Generated RGB",
                sublabel=f"+{ahead_s:.2f}s / +{self.prediction_horizon_seconds:.1f}s (+{ahead} steps)",
                progress=progress if index < len(replan.future) else 0.0,
                empty="no imagined RGB",
            )
            gen_depth = FrameStage(panel, color.VIDEO, x=334, y=68, width=tile_w, height=tile_h)
            gen_depth.show(
                replan.future_depth[index] if index < len(replan.future_depth) else None,
                label="Generated Depth",
                sublabel=f"+{ahead_s:.2f}s / +{self.prediction_horizon_seconds:.1f}s (+{ahead} steps)",
                progress=progress if index < len(replan.future_depth) else 0.0,
                empty="no imagined depth",
            )
            truth = FrameStage(panel, color.NEUTRAL, x=650, y=68, width=tile_w, height=tile_h)
            truth.show(
                self.recording.frames[actual] if actual < len(self.recording.frames) else None,
                label=self.truth_label,
                sublabel=f"+{ahead_s:.2f}s / +{self.prediction_horizon_seconds:.1f}s (+{ahead} steps)",
                progress=progress if actual < len(self.recording.frames) else 0.0,
                empty="episode over",
            )
        else:
            tile_w, tile_h = 390, 290
            gen_rgb = FrameStage(panel, color.FUTURE, x=48, y=66, width=tile_w, height=tile_h)
            gen_rgb.show(
                replan.future[index] if index < len(replan.future) else None,
                label="Generated RGB",
                sublabel=f"+{ahead_s:.2f}s / +{self.prediction_horizon_seconds:.1f}s (+{ahead} steps)",
                progress=progress if index < len(replan.future) else 0.0,
                empty="no imagined frames",
            )
            truth = FrameStage(panel, color.NEUTRAL, x=508, y=66, width=tile_w, height=tile_h)
            truth.show(
                self.recording.frames[actual] if actual < len(self.recording.frames) else None,
                label=self.truth_label,
                sublabel=f"+{ahead_s:.2f}s / +{self.prediction_horizon_seconds:.1f}s (+{ahead} steps)",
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
            (
                self.recording.instruction
                if len(self.recording.instruction) <= 180
                else self.recording.instruction[:177].rstrip() + "..."
            ),
            560,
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
        panel.card(
            "4  ACTION CHUNK",
            color.ACTION,
            f"next {count} chunk steps · +{self.prediction_horizon_seconds:.2f}s horizon @ {self.fps} Hz",
        )
        self.hand_view.draw(panel, replan, step)
        legend = (
            (18, "● prediction", color.ACTION.strong),
            (180, self.gt_legend, color.GREEN.strong),
            (480, "○ end of the path", color.HEADING),
        )
        for x, words, fill in legend:
            panel.text(x, 402, words, 13, fill, bold=True)
