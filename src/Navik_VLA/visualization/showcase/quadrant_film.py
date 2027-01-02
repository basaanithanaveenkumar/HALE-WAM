"""Default 4-quadrant (2x2) layout for training-time VLA/world-model samples."""

from __future__ import annotations

from collections.abc import Iterator

from PIL import Image, ImageDraw

from Navik_VLA.visualization.rollout.frame_stage import FrameStage
from Navik_VLA.visualization.rollout.lerobot_action_plot import LeRobotActionChunkPlot
from Navik_VLA.visualization.rollout.model_view_film import BOXES, HEIGHT, WIDTH
from Navik_VLA.visualization.rollout.panel import Panel
from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.fonts import get_font
from Navik_VLA.visualization.showcase.prediction import ShowcasePrediction


class BatchQuadrantFilm:
    """Renders one :class:`ShowcasePrediction` in the 2x2 quadrant layout.

    Quadrants match :class:`~Navik_VLA.visualization.rollout.model_view_film.ModelViewFilm`:
    past context (top-left), imagined RGB/Depth vs target future (top-right), prompt + reply
    (bottom-left), and LeRobot-style predicted vs true action chunk (bottom-right).
    """

    #: milliseconds each video tick stays on screen (before ``pace``)
    TICK_MS = 750
    HOLD_MS = 3000

    def __init__(self, prediction: ShowcasePrediction, pace: float = 1.0, dataset: str = "") -> None:
        self.prediction = prediction
        self.pace = pace
        self.dataset = dataset
        self._action_plotter = LeRobotActionChunkPlot(width=916, height=344, max_dims=6)

    def frames(self) -> Iterator[tuple[Image.Image, int]]:
        """Yield ``(image, duration_ms)`` pairs, playing history and future frames as video."""
        steps = self.prediction.num_steps
        horizon = max(len(self.prediction.sampling), len(self.prediction.future), 1)
        denoise = steps + 1 if steps > 0 else 0
        playback = list(range(1, horizon)) if steps > 0 else list(range(horizon))
        num_cams = max(1, int(getattr(self.prediction, "num_cameras", 1)))
        ctx_steps = (
            len(self.prediction.context) // num_cams
            if num_cams > 1 and len(self.prediction.context) % num_cams == 0
            else len(self.prediction.context)
        )
        total = max(denoise + len(playback), ctx_steps, 1)
        ref = self.prediction.predicted_actions
        if ref is None:
            ref = self.prediction.true_actions
        action_count = len(ref) if ref is not None else 0
        for tick in range(total):
            if tick < denoise:
                sample_step, future_index, phase = tick, 0, "denoise"
            else:
                sample_step = steps
                offset = tick - denoise
                future_index = playback[min(offset, len(playback) - 1)] if playback else 0
                phase = "playback"
            history_index = min(tick, ctx_steps - 1) if ctx_steps else 0
            cursor_idx = min(action_count - 1, int(tick * action_count / max(total, 1))) if action_count else 0
            duration = int((self.HOLD_MS if tick == total - 1 else self.TICK_MS) * self.pace)
            yield self._render_step(
                sample_step,
                history_index=history_index,
                future_index=future_index,
                horizon=horizon,
                phase=phase,
                cursor_idx=cursor_idx,
            ), duration

    def _render_step(
        self,
        sample_step: int,
        *,
        history_index: int = 0,
        future_index: int = 0,
        horizon: int = 1,
        phase: str = "playback",
        cursor_idx: int = 0,
    ) -> Image.Image:
        picture = Image.new("RGB", (WIDTH, HEIGHT), color.PAGE)
        draw = ImageDraw.Draw(picture)
        title = f"HALE-WAM · {self.dataset}" if self.dataset else "HALE-WAM"
        draw.text((20, 18), title, color.INK, get_font(26, bold=True))
        draw.text((WIDTH - 24, 27), self.prediction.footnote, color.HEADING, get_font(16), anchor="ra")

        self._draw_past(Panel(picture, BOXES["past"]), history_index=history_index)
        self._draw_future(
            Panel(picture, BOXES["future"]),
            sample_step,
            future_index=future_index,
            horizon=horizon,
            phase=phase,
        )
        self._draw_language(Panel(picture, BOXES["language"]))
        self._draw_actions(Panel(picture, BOXES["actions"]), cursor_idx=cursor_idx)
        return picture

    def _draw_past(self, panel: Panel, *, history_index: int = 0) -> None:
        hist_s = float(getattr(self.prediction, "history_horizon_seconds", 1.0) or 1.0)
        ctx = self.prediction.context
        num_cams = max(1, int(getattr(self.prediction, "num_cameras", 1)))
        frames_per_cam = (
            len(ctx) // num_cams if (num_cams > 1 and ctx and len(ctx) % num_cams == 0) else len(ctx)
        )
        panel.card(
            "1  PAST FRAMES",
            color.VIDEO,
            f"history window -{hist_s:.1f}s -> 0.0s ({frames_per_cam} frames)" if ctx else "history window",
        )
        if not ctx:
            stage = FrameStage(panel, color.VIDEO, x=18, y=62, width=648, height=290)
            stage.show(None, label="input history", empty="no context frames")
            return
        if num_cams == 3 and len(ctx) % 3 == 0:
            index = min(max(history_index, 0), frames_per_cam - 1)
            ago_s = hist_s * (frames_per_cam - 1 - index) / max(frames_per_cam - 1, 1)
            head_stage = FrameStage(panel, color.VIDEO, x=18, y=62, width=420, height=290)
            head_stage.show(
                ctx[index],
                label="head · t (0.00s)" if index == frames_per_cam - 1 else f"head · t − {ago_s:.2f}s",
                sublabel=f"frame {index + 1}/{frames_per_cam}",
                progress=(index + 1) / frames_per_cam,
            )
            left_stage = FrameStage(panel, color.VIDEO, x=452, y=62, width=214, height=138)
            left_stage.show(
                ctx[frames_per_cam + index],
                label="left wrist",
                progress=(index + 1) / frames_per_cam,
            )
            right_stage = FrameStage(panel, color.VIDEO, x=452, y=214, width=214, height=138)
            right_stage.show(
                ctx[2 * frames_per_cam + index],
                label="right wrist",
                progress=(index + 1) / frames_per_cam,
            )
            return

        stage = FrameStage(panel, color.VIDEO, x=18, y=62, width=648, height=290)
        index = min(max(history_index, 0), len(ctx) - 1)
        ago_s = hist_s * (len(ctx) - 1 - index) / max(len(ctx) - 1, 1)
        stage.show(
            ctx[index],
            label="t (0.00s)" if index == len(ctx) - 1 else f"t − {ago_s:.2f}s",
            sublabel=f"input frame {index + 1} of {len(ctx)}",
            progress=(index + 1) / len(ctx),
        )

    def _draw_future(
        self,
        panel: Panel,
        sample_step: int,
        *,
        future_index: int = 0,
        horizon: int = 1,
        phase: str = "playback",
    ) -> None:
        generated = self.prediction.sampling
        generated_depth = self.prediction.sampling_depth
        truth = self.prediction.future
        pred_s = float(getattr(self.prediction, "horizon_seconds", 3.0) or 3.0)
        ahead_s = pred_s * (future_index + 1) / max(horizon, 1)
        if self.prediction.num_steps > 0 and phase == "denoise":
            note = f"MeanFlow step {sample_step}/{self.prediction.num_steps} (+{ahead_s:.2f}s)"
        elif generated or truth:
            note = f"horizon +{pred_s:.1f}s · frame {future_index + 1} of {horizon} (+{ahead_s:.2f}s)"
        else:
            note = "no world model"
        panel.card("2  FUTURE FRAMES", color.FUTURE, note)
        progress = (future_index + 1) / max(horizon, 1)

        if generated and future_index < len(generated):
            path = generated[future_index]
            rgb_frame = path[min(max(sample_step, 0), len(path) - 1)]
        else:
            rgb_frame = None
        truth_frame = truth[future_index] if truth and future_index < len(truth) else None

        if generated_depth and future_index < len(generated_depth):
            dpath = generated_depth[future_index]
            depth_frame = dpath[min(max(sample_step, 0), len(dpath) - 1)]
            gen_rgb = FrameStage(panel, color.FUTURE, x=18, y=68, width=280, height=280)
            gen_rgb.show(
                rgb_frame,
                label="Generated RGB",
                sublabel=f"+{ahead_s:.2f}s / +{pred_s:.1f}s",
                progress=progress if rgb_frame is not None else 0.0,
                empty="no imagined RGB",
            )
            gen_depth = FrameStage(panel, color.VIDEO, x=334, y=68, width=280, height=280)
            gen_depth.show(
                depth_frame,
                label="Generated Depth",
                sublabel=f"+{ahead_s:.2f}s / +{pred_s:.1f}s",
                progress=progress if depth_frame is not None else 0.0,
                empty="no imagined depth",
            )
            truth_stage = FrameStage(panel, color.NEUTRAL, x=650, y=68, width=280, height=280)
            truth_stage.show(
                truth_frame,
                label="what the dataset showed",
                sublabel=f"+{ahead_s:.2f}s / +{pred_s:.1f}s" if truth_frame is not None else "no target frames",
                progress=progress if truth_frame is not None else 0.0,
                empty="no future frames",
            )
        else:
            generated_stage = FrameStage(panel, color.FUTURE, x=48, y=66, width=390, height=290)
            generated_stage.show(
                rgb_frame,
                label="generated by the model",
                sublabel=f"+{ahead_s:.2f}s / +{pred_s:.1f}s" if (generated or truth) else "no predicted frames",
                progress=progress if rgb_frame is not None else 0.0,
                empty="no world model",
            )
            truth_stage = FrameStage(panel, color.NEUTRAL, x=508, y=66, width=390, height=290)
            truth_stage.show(
                truth_frame,
                label="what the dataset showed",
                sublabel=f"+{ahead_s:.2f}s / +{pred_s:.1f}s" if truth_frame is not None else "no target frames",
                progress=progress if truth_frame is not None else 0.0,
                empty="no future frames",
            )

    def _draw_language(self, panel: Panel) -> None:
        panel.card("3  LANGUAGE", color.TEXT, "input and output")
        panel.text(18, 62, "INPUT", 13, color.SOFT, bold=True)
        panel.draw.rounded_rectangle(
            (panel.left + 18, panel.top + 84, panel.right - 18, panel.top + 220),
            12,
            color.TEXT.tint,
        )
        panel.paragraph(32, 96, self.prediction.instruction or "(none)", 600, size=16)
        panel.text(18, 240, "OUTPUT, written by the model", 13, color.SOFT, bold=True)
        panel.draw.rounded_rectangle(
            (panel.left + 18, panel.top + 262, panel.right - 18, panel.bottom - 18),
            12,
            color.CARD,
            color.TEXT.strong,
            2,
        )
        reply = " ".join((self.prediction.predicted_answer or "(empty)").split())
        if len(reply) > 180:
            reply = reply[:177].rstrip() + "..."
        panel.paragraph(32, 274, reply, 600, size=14)

    def _draw_actions(self, panel: Panel, *, cursor_idx: int = 0) -> None:
        ref = self.prediction.predicted_actions if self.prediction.predicted_actions is not None else self.prediction.true_actions
        count = len(ref) if ref is not None else 0
        hist_s = float(getattr(self.prediction, "history_horizon_seconds", 1.0) or 1.0)
        pred_s = float(getattr(self.prediction, "horizon_seconds", 3.0) or 3.0)
        panel.card("4  ACTION CHUNK", color.ACTION, f"LeRobot joint telemetry · -{hist_s:.1f}s -> +{pred_s:.1f}s ({count} steps)")
        pred = self.prediction.predicted_actions
        truth = self.prediction.true_actions
        if pred is None and truth is None:
            panel.text(24, 96, "no actions predicted", 16, color.SOFT)
            return
        plot = self._action_plotter.render(
            pred,
            truth,
            state_history=self.prediction.state_history,
            action_dim_mask=self.prediction.action_dim_mask,
            cursor_idx=cursor_idx,
            horizon_seconds=pred_s,
            history_horizon_seconds=hist_s,
        )
        panel.picture.paste(plot, (panel.left + 16, panel.top + 56))
