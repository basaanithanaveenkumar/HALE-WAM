"""Default 4-quadrant (2x2) layout for training-time VLA/world-model samples."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from PIL import Image, ImageDraw

from Halo_VLA.visualization.rollout.model_view_film import BOXES, HEIGHT, WIDTH
from Halo_VLA.visualization.rollout.panel import Panel
from Halo_VLA.visualization.showcase import palette as color
from Halo_VLA.visualization.showcase.fonts import get_font
from Halo_VLA.visualization.rollout.frame_stage import FrameStage
from Halo_VLA.visualization.showcase.prediction import ShowcasePrediction


class BatchQuadrantFilm:
    """Renders one :class:`ShowcasePrediction` in the 2x2 quadrant layout.

    Quadrants match :class:`~Halo_VLA.visualization.rollout.model_view_film.ModelViewFilm`:
    past context (top-left), imagined vs target future (top-right), prompt + reply
    (bottom-left), and predicted vs true action chunk (bottom-right). Temporal frames are
    always played one at a time in place, never tiled as separate thumbnails.
    """

    #: milliseconds each video tick stays on screen (before ``pace``)
    TICK_MS = 750
    HOLD_MS = 3000

    def __init__(self, prediction: ShowcasePrediction, pace: float = 1.0, dataset: str = "") -> None:
        self.prediction = prediction
        self.pace = pace
        self.dataset = dataset

    def frames(self) -> Iterator[tuple[Image.Image, int]]:
        """Yield ``(image, duration_ms)`` pairs, playing history and future frames as video."""
        steps = self.prediction.num_steps
        horizon = max(len(self.prediction.sampling), len(self.prediction.future), 1)
        denoise = steps + 1 if steps > 0 else 0
        # The last denoising tick already shows frame 0 finished, so playback continues from frame 1.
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
                # Play each future frame once, then hold the last one instead of rewinding.
                offset = tick - denoise
                future_index = playback[min(offset, len(playback) - 1)] if playback else 0
                phase = "playback"
            history_index = min(tick, ctx_steps - 1) if ctx_steps else 0
            # Reveal the action chunk across the same timeline, even without future frames.
            revealed = max(1, round(action_count * (tick + 1) / total)) if action_count else 0
            duration = int((self.HOLD_MS if tick == total - 1 else self.TICK_MS) * self.pace)
            yield self._render_step(
                sample_step,
                history_index=history_index,
                future_index=future_index,
                horizon=horizon,
                phase=phase,
                revealed_actions=revealed,
            ), duration

    def _render_step(
        self,
        sample_step: int,
        *,
        history_index: int = 0,
        future_index: int = 0,
        horizon: int = 1,
        phase: str = "playback",
        revealed_actions: int | None = None,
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
        self._draw_actions(
            Panel(picture, BOXES["actions"]),
            future_index=future_index,
            horizon=horizon,
            revealed=revealed_actions,
        )
        return picture

    def _draw_past(self, panel: Panel, *, history_index: int = 0) -> None:
        panel.card("1  PAST FRAMES", color.VIDEO, "the model's input · video playback")
        ctx = self.prediction.context
        if not ctx:
            stage = FrameStage(panel, color.VIDEO, x=18, y=62, width=580, height=270)
            stage.show(None, label="input history", empty="no context frames")
            return
        num_cams = max(1, int(getattr(self.prediction, "num_cameras", 1)))
        if num_cams == 3 and len(ctx) % 3 == 0:
            frames_per_cam = len(ctx) // 3
            index = min(max(history_index, 0), frames_per_cam - 1)
            ago = (frames_per_cam - 1 - index) * 5
            head_stage = FrameStage(panel, color.VIDEO, x=18, y=62, width=376, height=270)
            head_stage.show(
                ctx[index],
                label="head · t" if ago == 0 else f"head · t − {ago} steps",
                sublabel=f"frame {index + 1}/{frames_per_cam}",
                progress=(index + 1) / frames_per_cam,
            )
            left_stage = FrameStage(panel, color.VIDEO, x=408, y=62, width=190, height=130)
            left_stage.show(
                ctx[frames_per_cam + index],
                label="left wrist",
                progress=(index + 1) / frames_per_cam,
            )
            right_stage = FrameStage(panel, color.VIDEO, x=408, y=202, width=190, height=130)
            right_stage.show(
                ctx[2 * frames_per_cam + index],
                label="right wrist",
                progress=(index + 1) / frames_per_cam,
            )
            return

        stage = FrameStage(panel, color.VIDEO, x=18, y=62, width=580, height=270)
        index = min(max(history_index, 0), len(ctx) - 1)
        ago = (len(ctx) - 1 - index) * 5
        stage.show(
            ctx[index],
            label="t (last look)" if ago == 0 else f"t − {ago} steps",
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
        truth = self.prediction.future
        if self.prediction.num_steps > 0 and phase == "denoise":
            note = f"MeanFlow step {sample_step}/{self.prediction.num_steps}"
        elif generated or truth:
            note = f"world-state playback · frame {future_index + 1} of {horizon}"
        else:
            note = "no world model"
        panel.card("2  FUTURE FRAMES", color.FUTURE, note)
        ahead = (future_index + 1) * 5
        progress = (future_index + 1) / max(horizon, 1)

        generated_stage = FrameStage(panel, color.FUTURE, x=18, y=70, width=260, height=260)
        if generated and future_index < len(generated):
            path = generated[future_index]
            frame = path[min(max(sample_step, 0), len(path) - 1)]
        else:
            frame = None
        generated_stage.show(
            frame,
            label="generated by the model",
            sublabel=f"+{ahead} steps" if (generated or truth) else "no predicted frames",
            progress=progress if frame is not None else 0.0,
            empty="no world model",
        )

        truth_stage = FrameStage(panel, color.NEUTRAL, x=326, y=70, width=260, height=260)
        truth_frame = truth[future_index] if truth and future_index < len(truth) else None
        truth_stage.show(
            truth_frame,
            label="what the dataset showed",
            sublabel=f"+{ahead} steps" if truth_frame is not None else "no target frames",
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
        panel.paragraph(32, 96, self.prediction.instruction or "(none)", 550, size=16)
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
        panel.paragraph(32, 274, reply, 540, size=14)

    def _draw_actions(
        self,
        panel: Panel,
        *,
        future_index: int = 0,
        horizon: int = 1,
        revealed: int | None = None,
    ) -> None:
        ref = self.prediction.predicted_actions if self.prediction.predicted_actions is not None else self.prediction.true_actions
        count = len(ref) if ref is not None else 0
        panel.card("4  ACTION CHUNK", color.ACTION, f"next {count} commands: prediction vs truth")
        pred = self.prediction.predicted_actions
        truth = self.prediction.true_actions
        if pred is None and truth is None:
            panel.text(24, 96, "no actions predicted", 16, color.SOFT)
            return
        if revealed is None:
            revealed = max(1, round(count * (future_index + 1) / max(horizon, 1)))
        plot = _action_chunk_plot(pred, truth, revealed)
        panel.picture.paste(plot, (panel.left + 16, panel.top + 56))

def _action_chunk_plot(pred: np.ndarray | None, truth: np.ndarray | None, upto: int | None = None) -> Image.Image:
    """Per-dimension trajectory chart drawn with Pillow for speed in training.

    The scale and x positions are fixed from the full chunks, so revealing more commands
    never makes the lines jump; each of the first three dimensions gets its own vertical range.
    """
    width, height = 584, 344
    canvas = Image.new("RGB", (width, height), color.CARD)
    draw = ImageDraw.Draw(canvas)
    pred = _as_chunk(pred)
    truth = _as_chunk(truth)
    ref = pred if pred is not None else truth
    assert ref is not None
    dims = min(3, ref.shape[1])
    vals = [a[:, :dims] for a in (pred, truth) if a is not None]
    dims = min(dims, min(v.shape[1] for v in vals))
    spans = []
    for d in range(dims):
        lo = min(float(v[:, d].min()) for v in vals)
        hi = max(float(v[:, d].max()) for v in vals)
        spans.append((lo, max(hi - lo, 1e-4)))
    t_max = max(a.shape[0] for a in (pred, truth) if a is not None)
    shown = t_max if upto is None else max(1, min(int(upto), t_max))

    def to_xy(arr: np.ndarray, dim: int) -> list[tuple[int, int]]:
        if dim >= arr.shape[1]:
            return []
        lo, span = spans[dim]
        points = min(shown, arr.shape[0])
        pts = []
        for k in range(points):
            px = int(20 + (width - 40) * k / max(t_max - 1, 1))
            py = int(height - 32 - (height - 64) * (float(arr[k, dim]) - lo) / span)
            pts.append((px, py))
        return pts

    draw.rectangle((14, 14, width - 14, height - 24), outline=color.RULE, width=1)
    for d in range(dims):
        for arr, fill, line_width in ((truth, (21, 128, 61), 2), (pred, (184, 29, 44), 3)):
            pts = to_xy(arr, d) if arr is not None else []
            if len(pts) >= 2:
                draw.line(pts, fill=fill, width=line_width)
            elif len(pts) == 1:
                x, y = pts[0]
                radius = line_width + 1
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)
    draw.text((20, height - 20), "red: predicted   green: truth   (first 3 action dims)", color.HEADING, get_font(12))
    return canvas


def _as_chunk(values: np.ndarray | None) -> np.ndarray | None:
    """A finite ``[T, D]`` float array for plotting; one-dimensional input is a single column."""
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] == 0:
        return None
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
