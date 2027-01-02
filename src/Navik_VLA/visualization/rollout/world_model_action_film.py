"""The 2x2 World Model + Action Chunk video: Predicted RGB/Depth vs. GT RGB/Depth + LeRobot action curves."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from PIL import Image, ImageDraw

from Navik_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Navik_VLA.visualization.rollout.frame_stage import FrameStage
from Navik_VLA.visualization.rollout.lerobot_action_plot import LeRobotActionChunkPlot
from Navik_VLA.visualization.rollout.model_view_film import BOXES as MODEL_VIEW_BOXES
from Navik_VLA.visualization.rollout.model_view_film import HEIGHT, WIDTH
from Navik_VLA.visualization.rollout.panel import Panel
from Navik_VLA.visualization.rollout.replan import Replan
from Navik_VLA.visualization.rollout.run_label import RunLabel
from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.fonts import get_font

_WORLD_BOXES: dict[str, tuple[int, int, int, int]] = {
    "pred": (16, 72, 832, 508),
    "gt": (848, 72, 1664, 508),
    "context": MODEL_VIEW_BOXES["language"],
    "actions": MODEL_VIEW_BOXES["actions"],
}


class WorldModelActionFilm:
    """Renders Future World Model (RGB + Depth) Pred vs. GT alongside LeRobot Action Chunks.

    Follows the 1680 x 960 card aesthetic of :class:`ModelViewFilm` so Pretrain, Midtrain,
    and RL stages share one visual language.
    """

    def __init__(
        self,
        recording: EpisodeRecording,
        label: RunLabel,
        *,
        fps: int = 15,
        truth_label: str = "world model ground truth",
        history_horizon_seconds: float = 1.0,
        prediction_horizon_seconds: float = 3.0,
        action_dim_mask: np.ndarray | None = None,
    ) -> None:
        self.recording = recording
        self.label = label
        self.fps = max(1, int(fps))
        self.truth_label = truth_label
        self.history_horizon_seconds = float(history_horizon_seconds)
        self.prediction_horizon_seconds = float(prediction_horizon_seconds)
        self.action_dim_mask = action_dim_mask
        self._action_plotter = LeRobotActionChunkPlot(width=916, height=344, max_dims=6)

    def frames(self, every: int = 2) -> Iterator[tuple[Image.Image, int]]:
        """Yield ``(image, duration_ms)`` aligned across world-model futures and action chunks."""
        last = max(0, len(self.recording.frames) - 1)
        duration = max(40, int(1000 * max(1, every) / max(self.fps, 1)))
        for step in range(0, max(1, last), max(1, every)):
            replan = self.recording.replan_at(min(step, max(0, len(self.recording.frames) - 2)))
            count = max(len(replan.future), len(replan.gt_future), 1)
            step_per_fut = max(1.0, (self.prediction_horizon_seconds * self.fps) / count)
            future_index = min(max(0, int((step - replan.step) / step_per_fut)), count - 1)
            yield self._picture(step, replan, future_index=future_index), duration
        final_step = min(last, max(0, len(self.recording.frames) - 2))
        final_replan = self.recording.replan_at(final_step)
        final_count = max(len(final_replan.future), len(final_replan.gt_future), 1)
        yield self._picture(
            last,
            final_replan,
            future_index=final_count - 1,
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
        pred_rgb, pred_depth, gt_rgb, gt_depth = self._resolve_sequences(replan)
        has_depth = bool(pred_depth or gt_depth)
        self._draw_world_panel(
            Panel(picture, _WORLD_BOXES["pred"]),
            title="1  WORLD MODEL PREDICTION",
            signal=color.FUTURE,
            depth_signal=color.VIDEO,
            subtitle=f"horizon +{self.prediction_horizon_seconds:.1f}s · frame {future_index + 1} of {max(len(pred_rgb), 1)}",
            rgb_frames=pred_rgb,
            depth_frames=pred_depth,
            future_index=future_index,
            has_depth=has_depth,
            rgb_label="Predicted Future RGB",
            depth_label="Predicted Future Depth",
        )
        self._draw_world_panel(
            Panel(picture, _WORLD_BOXES["gt"]),
            title="2  WORLD MODEL GROUND TRUTH",
            signal=color.GREEN,
            depth_signal=color.STATE,
            subtitle=f"{self.truth_label} · frame {future_index + 1} of {max(len(gt_rgb), len(pred_rgb), 1)}",
            rgb_frames=gt_rgb,
            depth_frames=gt_depth,
            future_index=future_index,
            has_depth=has_depth,
            rgb_label="Ground-Truth Future RGB",
            depth_label="Ground-Truth Future Depth",
        )
        self._draw_context(
            Panel(picture, _WORLD_BOXES["context"]),
            step=step,
            replan=replan,
            future_index=future_index,
            pred_rgb=pred_rgb,
            pred_depth=pred_depth,
            gt_rgb=gt_rgb,
            gt_depth=gt_depth,
        )
        self._draw_actions(Panel(picture, _WORLD_BOXES["actions"]), replan=replan, step=step)
        return picture

    def _header(self, picture: Image.Image, step: int, finished: bool) -> None:
        draw = ImageDraw.Draw(picture)
        title = "World Model & Action Rollout"
        title_font = get_font(25, bold=True)
        draw.text((20, 18), title, color.INK, title_font)
        # Measure the rendered title so the subtitle never overlaps the last glyph.
        title_w = int(draw.textlength(title, font=title_font))
        draw.text(
            (20 + title_w + 24, 27),
            f"{self.recording.task}  ·  step {step}/{max(0, len(self.recording.frames) - 1)}"
            f"  ·  {step / self.fps:.1f} s",
            color.HEADING,
            get_font(16),
        )
        self.label.draw(picture)
        if finished:
            ok = self.recording.success
            if ok is None:
                fill = (71, 85, 105)
                label = "DATASET REPLAY"
                draw.rounded_rectangle((740, 16, 940, 56), 20, fill)
                draw.text((840, 36), label, color.WHITE, get_font(16, bold=True), anchor="mm")
            else:
                fill = color.GREEN.strong if ok else (220, 38, 38)
                draw.rounded_rectangle((770, 16, 930, 56), 20, fill)
                draw.text((850, 36), "SUCCESS" if ok else "FAILED", color.WHITE, get_font(19, bold=True), anchor="mm")

    def _resolve_sequences(
        self, replan: Replan
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        pred_rgb = list(replan.future)
        pred_depth = list(replan.future_depth)
        if replan.gt_future:
            gt_rgb = list(replan.gt_future)
        else:
            count = max(len(pred_rgb), 1)
            gt_rgb = []
            for idx in range(count):
                ahead_s = self.prediction_horizon_seconds * (idx + 1) / count
                pos = replan.step + max(1, int(round(ahead_s * self.fps)))
                if 0 <= pos < len(self.recording.frames):
                    gt_rgb.append(self.recording.frames[pos])
        gt_depth = list(replan.gt_future_depth)
        return pred_rgb, pred_depth, gt_rgb, gt_depth

    def _draw_world_panel(
        self,
        panel: Panel,
        *,
        title: str,
        signal: color.Signal,
        depth_signal: color.Signal,
        subtitle: str,
        rgb_frames: list[np.ndarray],
        depth_frames: list[np.ndarray],
        future_index: int,
        has_depth: bool,
        rgb_label: str,
        depth_label: str,
    ) -> None:
        count = max(len(rgb_frames), len(depth_frames), 1)
        idx = min(max(future_index, 0), count - 1)
        ahead_s = self.prediction_horizon_seconds * (idx + 1) / count
        panel.card(title, signal, subtitle)
        progress = (idx + 1) / count

        if has_depth:
            rgb_stage = FrameStage(panel, signal, x=18, y=56, width=380, height=232)
            rgb_stage.show(
                rgb_frames[idx] if idx < len(rgb_frames) else None,
                label=rgb_label,
                sublabel=f"+{ahead_s:.2f}s / +{self.prediction_horizon_seconds:.1f}s",
                progress=progress if idx < len(rgb_frames) else 0.0,
                empty="no RGB frame",
            )
            d_stage = FrameStage(panel, depth_signal, x=418, y=56, width=380, height=232)
            d_stage.show(
                depth_frames[idx] if idx < len(depth_frames) else None,
                label=depth_label,
                sublabel=f"+{ahead_s:.2f}s / +{self.prediction_horizon_seconds:.1f}s",
                progress=progress if idx < len(depth_frames) else 0.0,
                empty="depth unavailable",
            )
        else:
            rgb_stage = FrameStage(panel, signal, x=198, y=56, width=420, height=232)
            rgb_stage.show(
                rgb_frames[idx] if idx < len(rgb_frames) else None,
                label=rgb_label,
                sublabel=f"+{ahead_s:.2f}s / +{self.prediction_horizon_seconds:.1f}s",
                progress=progress if idx < len(rgb_frames) else 0.0,
                empty="no RGB frame",
            )

        # Bottom horizon filmstrip (+0.5s .. +3.0s).
        strip_n = min(6, count)
        thumb_w, thumb_h, gap = 118, 52, 12
        start_x = (816 - (strip_n * thumb_w + (strip_n - 1) * gap)) // 2
        strip_y = 358
        for f in range(strip_n):
            tx = start_x + f * (thumb_w + gap)
            frame = rgb_frames[f] if f < len(rgb_frames) else None
            border = signal.strong if f == idx else color.RULE
            if frame is not None:
                panel.image(frame, tx, strip_y, thumb_w, border, height=thumb_h)
            else:
                panel.draw.rounded_rectangle(
                    (panel.left + tx, panel.top + strip_y, panel.left + tx + thumb_w, panel.top + strip_y + thumb_h),
                    6,
                    color.CARD,
                    border,
                    1,
                )
            t_label = f"+{self.prediction_horizon_seconds * (f + 1) / count:.2f}s"
            panel.draw.text(
                (panel.left + tx + thumb_w // 2, panel.top + strip_y + thumb_h + 6),
                t_label,
                signal.strong if f == idx else color.SOFT,
                get_font(11, bold=(f == idx)),
                anchor="ma",
            )

    def _draw_context(
        self,
        panel: Panel,
        *,
        step: int,
        replan: Replan,
        future_index: int,
        pred_rgb: list[np.ndarray],
        pred_depth: list[np.ndarray],
        gt_rgb: list[np.ndarray],
        gt_depth: list[np.ndarray],
    ) -> None:
        panel.card(
            "3  OBSERVED CONTEXT & METRICS",
            color.VIDEO,
            f"anchor I(t={replan.step / self.fps:.2f}s) · history -{self.history_horizon_seconds:.1f}s -> 0.0s",
        )
        obs_idx = min(max(step, 0), max(0, len(self.recording.frames) - 1))
        obs_frame = self.recording.frames[obs_idx] if self.recording.frames else None
        Stage = FrameStage(panel, color.VIDEO, x=18, y=58, width=308, height=200)
        Stage.show(
            obs_frame,
            label=f"Observed t · step {obs_idx}",
            sublabel=f"replan @{replan.step} ({replan.step / self.fps:.2f}s)",
            progress=(obs_idx + 1) / max(len(self.recording.frames), 1),
        )

        # World-model L1 pixel readout & language summary box.
        mx, my = 342, 60
        panel.draw.rounded_rectangle((panel.left + mx, panel.top + my, panel.right - 18, panel.top + 258), 10, color.TEXT.tint, color.RULE, 1)
        panel.text(mx + 12, my + 10, "FRAME METRICS", 12, color.SOFT, bold=True)
        rgb_mae = self._pair_mae(pred_rgb, gt_rgb, future_index)
        depth_mae = self._pair_mae(pred_depth, gt_depth, future_index)
        panel.text(
            mx + 12,
            my + 32,
            f"RGB L1: {rgb_mae:.3f}" if rgb_mae is not None else "RGB L1: n/a",
            14,
            color.FUTURE.strong,
            bold=True,
        )
        panel.text(
            mx + 12,
            my + 54,
            f"Depth L1: {depth_mae:.3f}" if depth_mae is not None else "Depth L1: n/a",
            14,
            color.VIDEO.strong,
            bold=True,
        )
        panel.text(mx + 12, my + 84, "MODEL REPLY", 12, color.SOFT, bold=True)
        reply = " ".join((replan.reply or "(empty)").split())
        if len(reply) > 130:
            reply = reply[:127].rstrip() + "..."
        panel.paragraph(mx + 12, my + 104, reply, 290, size=13)

        panel.text(18, 326, "TASK INSTRUCTION", 12, color.SOFT, bold=True)
        panel.draw.rounded_rectangle((panel.left + 18, panel.top + 346, panel.right - 18, panel.bottom - 14), 10, color.CARD, color.RULE, 1)
        instr = self.recording.instruction
        if len(instr) > 150:
            instr = instr[:147].rstrip() + "..."
        panel.paragraph(28, 354, instr, 628, size=14)

    def _draw_actions(self, panel: Panel, *, replan: Replan, step: int) -> None:
        pred = np.asarray(replan.chunk, dtype=np.float32)
        if pred.ndim == 1:
            pred = pred[:, None]
        horizon = max(1, pred.shape[0])
        panel.card(
            "4  ACTION CHUNK · PRED vs GT",
            color.ACTION,
            f"LeRobot telemetry · -{self.history_horizon_seconds:.1f}s -> +{self.prediction_horizon_seconds:.1f}s ({horizon} steps)",
        )
        gt = replan.gt_chunk
        if gt is None:
            gt_all = np.asarray(self.recording.expert, dtype=np.float32)
            if gt_all.ndim == 1:
                gt_all = gt_all[:, None]
            gt = gt_all[replan.step : replan.step + horizon]
        span_steps = max(1.0, self.prediction_horizon_seconds * self.fps)
        cursor = max(0, min(int((step - replan.step) * horizon / span_steps), horizon - 1))
        plot = self._action_plotter.render(
            pred,
            gt if gt is not None and gt.size else None,
            state_history=replan.state_history,
            action_dim_mask=self.action_dim_mask,
            cursor_idx=cursor,
            horizon_seconds=self.prediction_horizon_seconds,
            history_horizon_seconds=self.history_horizon_seconds,
        )
        panel.picture.paste(plot, (panel.left + 16, panel.top + 56))

    @staticmethod
    def _pair_mae(seq_a: list[np.ndarray], seq_b: list[np.ndarray], idx: int) -> float | None:
        if idx >= len(seq_a) or idx >= len(seq_b):
            return None
        a = np.asarray(seq_a[idx], dtype=np.float32) / 255.0
        b = np.asarray(seq_b[idx], dtype=np.float32) / 255.0
        if a.shape != b.shape:
            return None
        return float(np.mean(np.abs(a - b)))
