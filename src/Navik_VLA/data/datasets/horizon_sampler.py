"""Shared physical-time sliding-window sampler for egocentric and simulation datasets."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HorizonWindowSampler:
    """Maps physical time horizons (seconds) onto frame and action-chunk indices.

    Shares one clock between history input frames/states, world-model future frames,
    and action chunks so pretraining (e.g. 15 fps human video) and midtraining
    (e.g. 10 Hz MuJoCo ALOHA) stay aligned in real seconds.
    """

    fps: float
    prediction_horizon_seconds: float
    history_horizon_seconds: float | None = None
    stride_horizon_seconds: float | None = None
    num_sample_frames: int = 3
    num_predict_frames: int = 5
    action_horizon: int = 16
    fallback_frame_stride: int = 1
    sparse_history: bool = False

    @staticmethod
    def round_half_up(value: float) -> int:
        """Round a float half-up (avoids Python's banker's rounding on .5 boundaries)."""
        if value >= 0.0:
            return int(math.floor(value + 0.5))
        return -int(math.floor(-value + 0.5))

    @property
    def pred_frames(self) -> float:
        """Prediction horizon expressed in frames."""
        return float(self.prediction_horizon_seconds) * float(self.fps)

    @property
    def pred_frame_step(self) -> float:
        """Spacing in frames between consecutive predicted future frames."""
        return self.pred_frames / max(1, self.num_predict_frames)

    @property
    def stride_frames(self) -> int:
        """Integer frame stride between consecutive sliding-window anchors."""
        if self.stride_horizon_seconds is not None and self.stride_horizon_seconds > 0:
            return max(1, self.round_half_up(float(self.stride_horizon_seconds) * float(self.fps)))
        return max(1, self.round_half_up(self.pred_frames))

    @property
    def has_history_horizon(self) -> bool:
        """True when an explicit past+current history horizon in seconds is configured."""
        return self.history_horizon_seconds is not None and float(self.history_horizon_seconds) > 0.0

    def anchors(self, length: int, *, require_full_horizon: bool = True) -> list[int]:
        """Return sliding-window anchor indices for an episode of ``length`` frames.

        When ``require_full_horizon`` is ``True``, only anchors with a full
        ``prediction_horizon_seconds`` future span are returned (clips shorter than the
        horizon yield ``[]``). When ``False``, clips with ``length >= 2`` fall back to
        ``[0]`` if no full window fits.
        """
        if length < 2:
            return []
        step = self.stride_frames
        span = self.pred_frames
        result: list[int] = []
        t = 0
        while t + span <= length + 1e-6:
            result.append(t)
            t += step
        if not result and not require_full_horizon:
            return [0]
        return result

    def history_indices(self, t: int, length: int) -> list[int]:
        """Return clamped past+current frame indices ending at anchor ``t``."""
        n = max(1, self.num_sample_frames)
        last = max(0, length - 1)

        def clamp(idx: int) -> int:
            return max(0, min(idx, last))

        if n == 1:
            return [clamp(t)]
        if self.sparse_history:
            # WAMology Fig. 10: episode first frame + past frames spaced 1s apart ending at t.
            stride_1s = max(1, self.round_half_up(float(self.fps) * 1.0))
            past_count = n - 1
            past = [clamp(t - (past_count - 1 - j) * stride_1s) for j in range(past_count)]
            return [0, *past]
        if self.has_history_horizon:
            hist_frames = float(self.history_horizon_seconds) * float(self.fps)
            hist_step = hist_frames / (n - 1)
        else:
            hist_step = self.pred_frame_step
        return [clamp(t - self.round_half_up((n - 1 - j) * hist_step)) for j in range(n)]

    def with_dt(
        self, dt_seconds: float, num_predict_frames: int | None = None
    ) -> HorizonWindowSampler:
        """Return a new sampler with frame spacing ``dt_seconds`` and optional frame count."""
        frames = int(num_predict_frames) if num_predict_frames is not None else self.num_predict_frames
        return HorizonWindowSampler(
            fps=self.fps,
            prediction_horizon_seconds=float(dt_seconds) * max(1, frames),
            history_horizon_seconds=self.history_horizon_seconds,
            stride_horizon_seconds=self.stride_horizon_seconds,
            num_sample_frames=self.num_sample_frames,
            num_predict_frames=frames,
            action_horizon=self.action_horizon,
            fallback_frame_stride=self.fallback_frame_stride,
        )

    def future_indices(self, t: int, length: int, num_frames: int | None = None) -> list[int]:
        """Return clamped future frame indices spanning ``(t, t + prediction_horizon_seconds]``."""
        p = max(1, num_frames if num_frames is not None else self.num_predict_frames)
        step = self.pred_frames / p
        last = max(0, length - 1)

        def clamp(idx: int) -> int:
            return max(0, min(idx, last))

        return [clamp(t + self.round_half_up((j + 1) * step)) for j in range(p)]

    def interpolate_actions(
        self,
        actions_arr: np.ndarray,
        t: int,
        hand_valid: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Linearly resample continuous actions ``[L, D]`` over ``[t, t + pred_frames)``.

        When ``hand_valid`` (``[L, 2]`` boolean for left ``[0:10]`` and right ``[10:20]``
        hands) is provided alongside 20-D bimanual hand actions, valid 3D poses are never
        interpolated with missing ``0.0`` placeholders and steps where neither hand is
        visible are masked to ``0``.
        """
        length, dim = actions_arr.shape
        horizon = max(1, self.action_horizon)
        span = self.pred_frames
        max_idx = float(max(0, length - 1))
        out = np.empty((horizon, dim), dtype=np.float32)
        valid = np.empty((horizon,), dtype=np.int64)
        use_hand_mask = hand_valid is not None and dim == 20 and hand_valid.shape == (length, 2)
        for k in range(horizon):
            pos = t + k * span / horizon
            in_bounds = pos <= max_idx + 1e-6
            pos_c = min(max(0.0, pos), max_idx)
            lo = int(math.floor(pos_c))
            hi = min(lo + 1, length - 1)
            weight = pos_c - lo
            if use_hand_mask:
                assert hand_valid is not None
                for h in (0, 1):
                    sl = slice(h * 10, (h + 1) * 10)
                    v_lo = bool(hand_valid[lo, h])
                    v_hi = bool(hand_valid[hi, h])
                    if v_lo and v_hi:
                        out[k, sl] = (1.0 - weight) * actions_arr[lo, sl] + weight * actions_arr[hi, sl]
                    elif v_lo:
                        out[k, sl] = actions_arr[lo, sl] if weight < 0.5 else 0.0
                    elif v_hi:
                        out[k, sl] = actions_arr[hi, sl] if weight >= 0.5 else 0.0
                    else:
                        out[k, sl] = 0.0
                nearest = lo if weight < 0.5 else hi
                valid[k] = 1 if (in_bounds and bool(hand_valid[nearest].any())) else 0
            else:
                out[k] = (1.0 - weight) * actions_arr[lo] + weight * actions_arr[hi]
                valid[k] = 1 if in_bounds else 0
        return out, valid

    def frame_action_steps(self, num_frames: int | None = None) -> tuple[int, ...]:
        """Map each predicted future frame index to the matching action-chunk step index."""
        p = max(1, num_frames if num_frames is not None else self.num_predict_frames)
        horizon = max(1, self.action_horizon)
        return tuple(
            min(horizon - 1, max(0, self.round_half_up((f + 1) * horizon / p) - 1))
            for f in range(p)
        )
