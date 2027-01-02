"""Plots predicted vs. ground-truth action chunk curves in LeRobot telemetry style."""

from __future__ import annotations

import numpy as np

from Navik_VLA.data.datasets.horizon_sampler import HorizonWindowSampler
from Navik_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Navik_VLA.visualization.rollout.lerobot_action_plot import LeRobotActionChunkPlot
from Navik_VLA.visualization.rollout.panel import Panel
from Navik_VLA.visualization.rollout.replan import Replan


class ActionCurveView:
    """Draws active embodiment action dimensions (predicted vs. dataset GT) with playback cursor."""

    def __init__(
        self,
        recording: EpisodeRecording,
        *,
        max_dims: int = 6,
        fps: int = 15,
        prediction_horizon_seconds: float | None = None,
        history_horizon_seconds: float = 1.0,
        action_dim_mask: np.ndarray | None = None,
    ) -> None:
        self.recording = recording
        self.max_dims = max(1, int(max_dims))
        self.fps = max(1, int(fps))
        self.prediction_horizon_seconds = (
            float(prediction_horizon_seconds) if prediction_horizon_seconds is not None else None
        )
        self.history_horizon_seconds = float(history_horizon_seconds)
        self.action_dim_mask = action_dim_mask
        self._plotter = LeRobotActionChunkPlot(width=916, height=344, max_dims=self.max_dims)

    def draw(self, panel: Panel, replan: Replan, step: int) -> None:
        pred = np.asarray(replan.chunk, dtype=np.float32)
        if pred.ndim == 1:
            pred = pred[:, None]
        horizon = max(1, pred.shape[0])
        horizon_s = self.prediction_horizon_seconds if self.prediction_horizon_seconds is not None else (horizon / self.fps)
        if replan.gt_chunk is not None and replan.gt_chunk.size > 0:
            gt = np.asarray(replan.gt_chunk, dtype=np.float32)
            if gt.ndim == 1:
                gt = gt[:, None]
        else:
            gt_all = np.asarray(self.recording.expert, dtype=np.float32)
            if gt_all.ndim == 1:
                gt_all = gt_all[:, None]
            if gt_all.shape[0] > 1:
                gt, _ = HorizonWindowSampler(
                    fps=float(self.fps),
                    prediction_horizon_seconds=float(horizon_s),
                    history_horizon_seconds=self.history_horizon_seconds,
                    action_horizon=horizon,
                ).interpolate_actions(gt_all, replan.step)
            else:
                gt = gt_all[replan.step : replan.step + horizon]
        span_steps = max(1.0, horizon_s * self.fps)
        cursor = max(0, min(int((step - replan.step) * horizon / span_steps), horizon - 1))
        plot = self._plotter.render(
            pred,
            gt if gt.size else None,
            state_history=replan.state_history,
            action_dim_mask=self.action_dim_mask,
            cursor_idx=cursor,
            horizon_seconds=horizon_s,
            history_horizon_seconds=self.history_horizon_seconds,
        )
        panel.picture.paste(plot, (panel.left + 16, panel.top + 54))
