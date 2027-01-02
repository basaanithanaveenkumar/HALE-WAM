"""LeRobot-style multi-joint action/state time-series plot with synchronized playback cursor."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from Navik_VLA.data.datasets.embodiment_slots import EmbodimentSlots
from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.fonts import get_font

_ALOHA_NAMES: tuple[str, ...] = (
    "L.waist", "L.shoulder", "L.elbow", "L.forearm", "L.wrist_ang", "L.wrist_rot", "L.grip",
    "R.waist", "R.shoulder", "R.elbow", "R.forearm", "R.wrist_ang", "R.wrist_rot", "R.grip",
)
_PANDA_NAMES: tuple[str, ...] = (
    *(f"L.j{i}" for i in range(1, 8)), "L.grip",
    *(f"R.j{i}" for i in range(1, 8)), "R.grip",
)
_AIRBOT_NAMES: tuple[str, ...] = (
    *(f"L.j{i}" for i in range(1, 7)), "L.grip",
    *(f"R.j{i}" for i in range(1, 7)), "R.grip",
    *(f"body.{i}" for i in range(22)),
)
_EGO_NAMES: tuple[str, ...] = (
    "L.x", "L.y", "L.z", "L.rx", "L.ry", "L.rz", "L.rw", "L.open", "L.aux1", "L.aux2",
    "R.x", "R.y", "R.z", "R.rx", "R.ry", "R.rz", "R.rw", "R.open", "R.aux1", "R.aux2",
)
_JOINT_COLORS: tuple[tuple[int, int, int], ...] = (
    (220, 38, 38),
    (37, 99, 235),
    (217, 119, 6),
    (124, 58, 237),
    (13, 148, 136),
    (219, 39, 119),
)


class LeRobotActionChunkPlot:
    """Renders a LeRobot-style multi-joint action/state telemetry chart with live cursor readouts.

    Automatically restricts to active embodiment joints via ``action_dim_mask`` (or non-zero
    ``EmbodimentSlots`` detection), selects up to ``max_dims`` most active joints, draws
    ground-truth vs. predicted action chunks (plus optional ``observation.state`` history), and
    places a synchronized vertical playback cursor with per-joint numerical readouts.
    """

    def __init__(self, *, width: int = 916, height: int = 344, max_dims: int = 6) -> None:
        self.width = max(320, int(width))
        self.height = max(200, int(height))
        self.max_dims = max(1, int(max_dims))

    @staticmethod
    def _to_2d(values: np.ndarray | None) -> np.ndarray | None:
        if values is None:
            return None
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            return None
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _resolve_active_slice(
        pred: np.ndarray | None,
        truth: np.ndarray | None,
        action_dim_mask: np.ndarray | None,
    ) -> tuple[int, int, tuple[str, ...]]:
        ref = truth if truth is not None else pred
        assert ref is not None
        total_dim = int(ref.shape[1])

        if action_dim_mask is not None:
            m = np.asarray(action_dim_mask, dtype=np.float32).reshape(-1)
            nz = np.flatnonzero(m[:total_dim] > 0.5)
            if nz.size > 0:
                start, stop = int(nz[0]), int(nz[-1]) + 1
                width = stop - start
                if start == 56 and width == 14:
                    return start, stop, _ALOHA_NAMES
                if start == 54 and width == 16:
                    return start, stop, _PANDA_NAMES
                if start == 20 and width == 36:
                    return start, stop, _AIRBOT_NAMES
                if start == 0 and width == 20:
                    return start, stop, _EGO_NAMES
                return start, stop, tuple(f"j{i}" for i in range(width))

        if total_dim >= EmbodimentSlots.UNIFIED_DIM:
            # Infer embodiment slot from non-zero activity in truth (or pred).
            for emb, names in (
                ("bimanual_panda", _PANDA_NAMES),
                ("aloha", _ALOHA_NAMES),
                ("airbot_mmk2", _AIRBOT_NAMES),
                ("egocentric", _EGO_NAMES),
            ):
                s, e = EmbodimentSlots.slice_for(emb, total_dim)
                if np.abs(ref[:, s:e]).max() > 1e-5:
                    return s, e, names
            s, e = EmbodimentSlots.slice_for("bimanual_panda", total_dim)
            return s, e, _PANDA_NAMES

        if total_dim == 16:
            return 0, 16, _PANDA_NAMES
        if total_dim == 14:
            return 0, 14, _ALOHA_NAMES
        if total_dim == 20:
            return 0, 20, _EGO_NAMES
        if total_dim == 36:
            return 0, 36, _AIRBOT_NAMES
        return 0, total_dim, tuple(f"j{i}" for i in range(total_dim))

    def _select_dims(
        self,
        pred_s: np.ndarray | None,
        truth_s: np.ndarray | None,
        width: int,
    ) -> list[int]:
        if width <= self.max_dims:
            return list(range(width))
        scores = np.zeros(width, dtype=np.float32)
        if truth_s is not None and truth_s.shape[0] > 0:
            gt_max = np.max(np.abs(truth_s), axis=0)
            active = gt_max > 1e-6
            if int(active.sum()) > 0:
                scores = np.where(
                    active,
                    np.ptp(truth_s, axis=0) + 2.0 * np.std(truth_s, axis=0) + 0.05 * gt_max,
                    -1.0,
                )
                if pred_s is not None and pred_s.shape[0] > 0 and pred_s.shape[1] == width:
                    scores = np.where(active, scores + 0.02 * np.std(pred_s, axis=0), -1.0)
                top = np.argsort(-scores)[: self.max_dims]
                return sorted(int(i) for i in top)
        if pred_s is not None and pred_s.shape[0] > 0:
            scores += np.std(pred_s, axis=0) + 0.1 * np.max(np.abs(pred_s), axis=0)
        top = np.argsort(-scores)[: self.max_dims]
        return sorted(int(i) for i in top)

    def render(
        self,
        pred: np.ndarray | None,
        truth: np.ndarray | None,
        *,
        state_history: np.ndarray | None = None,
        action_dim_mask: np.ndarray | None = None,
        cursor_idx: int | None = None,
        horizon_seconds: float = 3.0,
        history_horizon_seconds: float = 1.0,
    ) -> Image.Image:
        """Draw the LeRobot-style multi-joint chart and return an RGB ``PIL.Image``."""
        canvas = Image.new("RGB", (self.width, self.height), color.PAGE)
        draw = ImageDraw.Draw(canvas)

        pred_2d = self._to_2d(pred)
        truth_2d = self._to_2d(truth)
        state_2d = self._to_2d(state_history)
        if pred_2d is None and truth_2d is None:
            draw.text((20, 20), "No actions predicted", color.SOFT, get_font(15))
            return canvas

        start, stop, names = self._resolve_active_slice(pred_2d, truth_2d, action_dim_mask)
        pred_s = pred_2d[:, start:stop] if pred_2d is not None and pred_2d.shape[1] >= stop else pred_2d
        truth_s = truth_2d[:, start:stop] if truth_2d is not None and truth_2d.shape[1] >= stop else truth_2d
        state_s = state_2d[:, start:stop] if state_2d is not None and state_2d.shape[1] >= stop else None

        active_w = (truth_s if truth_s is not None else pred_s).shape[1]
        chosen = self._select_dims(pred_s, truth_s, active_w)
        n_panels = len(chosen)
        t_chunk = max(
            pred_s.shape[0] if pred_s is not None else 0,
            truth_s.shape[0] if truth_s is not None else 0,
            1,
        )
        cur = t_chunk - 1 if cursor_idx is None else max(0, min(int(cursor_idx), t_chunk - 1))

        # Top telemetry header + legend bar.
        mae_txt = ""
        if pred_s is not None and truth_s is not None:
            m_t = min(pred_s.shape[0], truth_s.shape[0])
            m_d = min(pred_s.shape[1], truth_s.shape[1])
            chunk_mae = float(np.mean(np.abs(pred_s[:m_t, :m_d] - truth_s[:m_t, :m_d])))
            mae_txt = f"  |  chunk MAE {chunk_mae:.3f}"
        header_h = 26
        draw.text(
            (4, 4),
            f"step {cur + 1}/{t_chunk}  (+{(cur + 1) * horizon_seconds / t_chunk:.2f}s / {horizon_seconds:.1f}s){mae_txt}",
            color.INK,
            get_font(12, bold=True),
        )
        legend_x = max(360, self.width - 370)
        draw.line([(legend_x, 12), (legend_x + 16, 12)], fill=(21, 128, 61), width=3)
        draw.text((legend_x + 20, 4), "action.gt", color.HEADING, get_font(11, bold=True))
        draw.line([(legend_x + 92, 12), (legend_x + 108, 12)], fill=(220, 38, 38), width=3)
        draw.text((legend_x + 112, 4), "pred.chunk", color.HEADING, get_font(11, bold=True))
        if state_s is not None and state_s.shape[0] >= 2:
            draw.line([(legend_x + 190, 12), (legend_x + 206, 12)], fill=(100, 116, 139), width=2)
            draw.text((legend_x + 210, 4), "obs.state", color.SOFT, get_font(11))
        draw.line([(self.width - 74, 5), (self.width - 74, 19)], fill=(37, 99, 235), width=2)
        draw.text((self.width - 68, 4), "cursor", (37, 99, 235), get_font(11, bold=True))

        cols = 3 if n_panels >= 3 else n_panels
        rows = (n_panels + cols - 1) // cols
        gap_x, gap_y = 10, 10
        cell_w = (self.width - (cols - 1) * gap_x) // max(cols, 1)
        cell_h = (self.height - header_h - (rows - 1) * gap_y) // max(rows, 1)

        hist_steps = state_s.shape[0] if (state_s is not None and state_s.shape[0] >= 2) else 0
        t_min = -float(history_horizon_seconds) if hist_steps >= 2 else 0.0
        t_max = float(horizon_seconds)
        t_span = max(t_max - t_min, 1e-4)

        for idx, dim in enumerate(chosen):
            r_idx, c_idx = divmod(idx, cols)
            cx = c_idx * (cell_w + gap_x)
            cy = header_h + r_idx * (cell_h + gap_y)
            draw.rounded_rectangle((cx, cy, cx + cell_w, cy + cell_h), 8, color.CARD, color.RULE, 1)

            j_name = names[dim] if dim < len(names) else f"j{dim}"
            j_col = _JOINT_COLORS[idx % len(_JOINT_COLORS)]
            p_seq = pred_s[:, dim] if pred_s is not None and dim < pred_s.shape[1] else np.zeros(0, dtype=np.float32)
            g_seq = truth_s[:, dim] if truth_s is not None and dim < truth_s.shape[1] else np.zeros(0, dtype=np.float32)
            s_seq = state_s[:, dim] if state_s is not None and dim < state_s.shape[1] else np.zeros(0, dtype=np.float32)

            p_cur = f"{p_seq[min(cur, len(p_seq) - 1)]:+.2f}" if p_seq.size else "--"
            g_cur = f"{g_seq[min(cur, len(g_seq) - 1)]:+.2f}" if g_seq.size else "--"
            draw.ellipse((cx + 8, cy + 8, cx + 16, cy + 16), fill=j_col)
            draw.text((cx + 21, cy + 4), j_name, color.INK, get_font(12, bold=True))
            draw.text(
                (cx + cell_w - 8, cy + 5),
                f"p:{p_cur} g:{g_cur}",
                color.HEADING,
                get_font(11),
                anchor="ra",
            )

            vals_list = [a for a in (p_seq, g_seq, s_seq) if a.size > 0]
            vals = np.concatenate(vals_list) if vals_list else np.zeros(1, dtype=np.float32)
            vmin, vmax = float(np.min(vals)), float(np.max(vals))
            pad = max(0.08, 0.12 * (vmax - vmin))
            vmin -= pad
            vmax += pad

            pl, pr = cx + 36, cx + cell_w - 10
            pt, pb = cy + 25, cy + cell_h - 19

            # Subtle gridlines & zero-line.
            for frac in (0.0, 0.5, 1.0):
                gy = int(pb - frac * (pb - pt))
                draw.line([(pl, gy), (pr, gy)], fill=(235, 238, 243), width=1)
            if vmin < 0.0 < vmax:
                zy = int(pb - ((0.0 - vmin) / (vmax - vmin)) * (pb - pt))
                draw.line([(pl, zy), (pr, zy)], fill=(203, 213, 225), width=1)

            draw.text((cx + 6, pt - 4), f"{vmax:+.2f}", color.SOFT, get_font(9))
            draw.text((cx + 6, pb - 7), f"{vmin:+.2f}", color.SOFT, get_font(9))

            def _t_to_x(t_sec: float) -> float:
                return pl + ((t_sec - t_min) / t_span) * (pr - pl)

            def _to_xy(seq: np.ndarray, t0: float, t1: float) -> list[tuple[float, float]]:
                n_pts = max(len(seq) - 1, 1)
                return [
                    (
                        _t_to_x(t0 + (i / n_pts) * (t1 - t0) if len(seq) > 1 else t0),
                        pb - ((float(v) - vmin) / (vmax - vmin)) * (pb - pt),
                    )
                    for i, v in enumerate(seq)
                ]

            if hist_steps >= 2 and s_seq.size >= 2:
                s_pts = _to_xy(s_seq, -float(history_horizon_seconds), 0.0)
                draw.line(s_pts, fill=(100, 116, 139), width=2)
                x0_div = _t_to_x(0.0)
                draw.line([(x0_div, pt), (x0_div, pb)], fill=(180, 192, 208), width=1)

            chunk_end_s = float(horizon_seconds) * max(t_chunk - 1, 1) / max(t_chunk, 1)
            if g_seq.size >= 2:
                draw.line(_to_xy(g_seq, 0.0, chunk_end_s), fill=(21, 128, 61), width=2)
            if p_seq.size >= 2:
                p_pts = _to_xy(p_seq, 0.0, chunk_end_s)
                draw.line(p_pts, fill=j_col, width=2)
                for px, py in p_pts:
                    draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=j_col)

            # Synchronized vertical playback cursor.
            cur_t = float(horizon_seconds) * cur / max(t_chunk, 1)
            cur_x = _t_to_x(cur_t)
            draw.line([(cur_x, pt), (cur_x, pb)], fill=(37, 99, 235), width=2)
            if p_seq.size > 0:
                pv = float(p_seq[min(cur, len(p_seq) - 1)])
                py = pb - ((pv - vmin) / (vmax - vmin)) * (pb - pt)
                draw.ellipse((cur_x - 4, py - 4, cur_x + 4, py + 4), fill=j_col, outline=(255, 255, 255), width=1)

            draw.text(
                (pl, cy + cell_h - 15),
                f"-{history_horizon_seconds:.1f}s" if hist_steps >= 2 else "0.0s",
                color.SOFT,
                get_font(9),
            )
            if hist_steps >= 2:
                draw.text((_t_to_x(0.0), cy + cell_h - 15), "0.0s", color.SOFT, get_font(9), anchor="ma")
            draw.text((pr, cy + cell_h - 15), f"+{horizon_seconds:.1f}s", color.SOFT, get_font(9), anchor="ra")

        return canvas
