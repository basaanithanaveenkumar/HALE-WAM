"""End-to-end tests for physical-time history and prediction horizon alignment."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import ImageDraw

from Halo_VLA.data.datasets.hf_streaming.airbot_mmk2_dataset import AirbotMMK2Dataset
from Halo_VLA.data.datasets.hf_streaming.hf_streaming_config import HFStreamingConfig
from Halo_VLA.data.datasets.horizon_sampler import HorizonWindowSampler
from Halo_VLA.data.datasets.simulation_bc_dataset import SimulationBCDataset
from Halo_VLA.training.model_factory import ModelFactory
from Halo_VLA.training.train_arg_parser import parse_args
from Halo_VLA.visualization.rollout.action_curve_view import ActionCurveView
from Halo_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Halo_VLA.visualization.rollout.model_view_film import ModelViewFilm
from Halo_VLA.visualization.rollout.replan import Replan
from Halo_VLA.visualization.rollout.run_label import RunLabel
from Halo_VLA.visualization.showcase.prediction import ShowcasePrediction
from Halo_VLA.visualization.showcase.quadrant_film import BatchQuadrantFilm


def test_airbot_mmk2_dataset_follows_physical_history_and_prediction_horizon(tmp_path: Path) -> None:
    """Airbot MMK2 @ 30fps must align history to [-1.0s, 0.0s], futures to +3.0s, and 16 actions across 3.0s."""
    info_path = tmp_path / "info.json"
    info_path.write_text(json.dumps({"total_episodes": 1, "chunks_size": 1000, "fps": 30}))
    n_frames = 150  # 5.0 seconds @ 30fps
    states = [np.full(14, float(i), dtype=np.float32) for i in range(n_frames)]
    actions = [np.full(14, float(i), dtype=np.float32) for i in range(n_frames)]
    df = pd.DataFrame(
        {
            "observation.state": states,
            "action": actions,
            "task_index": [0] * n_frames,
            "subtask_annotation": [0] * n_frames,
        }
    )
    pq_path = tmp_path / "ep0.parquet"
    df.to_parquet(pq_path)
    vid_path = tmp_path / "ep0.mp4"
    vid_path.write_bytes(b"fake")

    fake_frames = [np.full((32, 32, 3), min(255, i), dtype=np.uint8) for i in range(n_frames)]

    def _fake_hf_download(repo_id: str, filename: str, repo_type: str = "dataset") -> str:
        if filename == "meta/info.json":
            return str(info_path)
        if filename.endswith(".parquet"):
            return str(pq_path)
        return str(vid_path)

    cfg = HFStreamingConfig(
        img_size=32,
        num_sample_frames=3,
        num_predict_frames=6,
        frame_stride=5,
        prediction_horizon_seconds=3.0,
        history_horizon_seconds=1.0,
        stride_horizon_seconds=1.0,
        action_horizon=16,
        action_dim=70,
        state_dim=70,
        max_samples=2,
        max_episodes=1,
    )
    ds = AirbotMMK2Dataset(cfg)
    ds._tasks = {0: "stack the cup"}
    ds._subtasks = {0: "pick cup"}

    with patch("huggingface_hub.hf_hub_download", side_effect=_fake_hf_download), patch.object(
        ds, "_decode_video_frames", return_value=fake_frames
    ), patch.object(ds, "img_transform", side_effect=lambda im: torch.full((3, 32, 32), float(np.asarray(im)[0, 0, 0]))):
        samples = list(ds._iter_raw_windows())

    assert len(samples) == 2
    # Anchor 0: t=0, history clamped to [0,0,0], futures at [15,30,45,60,75,90] (+0.5s .. +3.0s).
    # Anchor 1: stride 1.0s = 30 frames -> t=30! History [0, 15, 30] (-1.0s, -0.5s, 0.0s), futures [45..120].
    _, hist1, fut1, state1, act1, mask1, _ = samples[1]
    assert hist1.shape == (3, 3, 32, 32)
    assert fut1.shape == (6, 3, 32, 32)
    assert torch.allclose(hist1[:, 0, 0, 0], torch.tensor([0.0, 15.0, 30.0]))
    assert torch.allclose(fut1[:, 0, 0, 0], torch.tensor([45.0, 60.0, 75.0, 90.0, 105.0, 120.0]))
    assert state1.shape == (3, 70)
    # 16 interpolated action steps spanning [30, 120) @ 30fps -> step k=0 is 30.0, step k=15 is 30 + 15*90/16 = 114.375.
    assert act1.shape == (16, 70)
    assert mask1.shape == (16,) and int(mask1.sum()) == 16
    assert float(act1[0, 20]) == pytest.approx(30.0, abs=1e-4)
    assert float(act1[-1, 20]) == pytest.approx(30.0 + 15.0 * 90.0 / 16.0, abs=1e-3)


def test_simulation_bc_horizon_alignment_10hz() -> None:
    cfg = HFStreamingConfig(
        img_size=32,
        num_sample_frames=3,
        num_predict_frames=6,
        frame_stride=5,
        prediction_horizon_seconds=3.0,
        history_horizon_seconds=1.0,
        stride_horizon_seconds=1.0,
        action_horizon=16,
        action_dim=70,
        state_dim=70,
        max_samples=2,
        max_episodes=1,
    )
    ds = SimulationBCDataset(
        cfg,
        sim_episodes=1,
        cameras=("overhead_cam",),
        predict_cameras=("overhead_cam",),
        task_kind="multi_task",
        num_tasks=1,
    )
    items = list(ds)
    assert len(items) == 2
    assert items[0]["images"].shape == (3, 3, 32, 32)
    assert items[0]["states"].shape == (3, 70)
    assert items[0]["future_frames"].shape == (6, 3, 32, 32)
    assert items[0]["actions"].shape == (16, 70)

    sampler = HorizonWindowSampler(
        fps=10.0,
        prediction_horizon_seconds=3.0,
        history_horizon_seconds=1.0,
        stride_horizon_seconds=1.0,
        num_sample_frames=3,
        num_predict_frames=6,
        action_horizon=16,
    )
    assert sampler.history_indices(10, 100) == [0, 5, 10]
    assert sampler.future_indices(10, 100) == [15, 20, 25, 30, 35, 40]


@pytest.mark.parametrize(
    "config_path",
    [
        "configs/nimbus/pretrain.yaml",
        "configs/nimbus/pretrain_mix.yaml",
        "configs/nimbus/midtrain.yaml",
    ],
)
def test_nimbus_configs_preserve_full_history_and_prediction_horizons(config_path: str) -> None:
    args = parse_args(["--config", config_path])
    cfg = ModelFactory(args).config()
    assert cfg.world_model_context_window == 3
    assert cfg.num_visual_predict_frames == 6
    assert cfg.num_sample_frames == 3
    assert cfg.history_horizon_seconds == pytest.approx(1.0)
    assert cfg.prediction_horizon_seconds == pytest.approx(3.0)
    assert cfg.world_model_fps == pytest.approx(2.0)


def test_quadrant_and_model_view_films_preserve_all_6_frames_and_physical_time_labels(monkeypatch) -> None:
    captured_labels: list[str] = []
    orig_text = ImageDraw.ImageDraw.text

    def _spy_text(self, xy, text, *args, **kwargs):
        captured_labels.append(str(text))
        return orig_text(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", _spy_text)

    frame = np.full((64, 64, 3), 100, dtype=np.uint8)
    depth = np.full((64, 64, 3), 160, dtype=np.uint8)
    pred = ShowcasePrediction(
        instruction="stack the cup",
        context=[frame, frame, frame],
        future=[frame] * 6,
        sampling=[[frame, frame] for _ in range(6)],
        sampling_depth=[[depth, depth] for _ in range(6)],
        gt_depth=[depth] * 6,
        state=np.zeros(70, dtype=np.float32),
        state_history=np.zeros((3, 70), dtype=np.float32),
        true_actions=np.zeros((16, 70), dtype=np.float32),
        predicted_actions=np.zeros((16, 70), dtype=np.float32),
        footnote="epoch 1",
        horizon_seconds=3.0,
        history_horizon_seconds=1.0,
    )
    q_frames = list(BatchQuadrantFilm(pred, dataset="pretrain_mix").frames())
    assert len(q_frames) == 7  # 2 denoise ticks (steps=1) + 5 remaining future playback ticks = 6 future frames total
    joined = "\n".join(captured_labels)
    assert "-1.0s" in joined and "+3.0s" in joined and "+3.00s / +3.0s" in joined

    captured_labels.clear()
    ep_frames = [frame.copy() for _ in range(40)]
    rec = EpisodeRecording(
        task="carry_bar",
        instruction="lift",
        success=True,
        frames=ep_frames,
        positions=[np.zeros(1, dtype=np.float32) for _ in ep_frames],
        states=[np.zeros(14, dtype=np.float32) for _ in ep_frames],
        replans=[
            Replan(
                step=0,
                history=[frame, frame, frame],
                future=[frame] * 6,
                reply="lifting",
                chunk=np.zeros((16, 14), dtype=np.float32),
                future_depth=[depth] * 6,
            )
        ],
        expert=np.zeros((40, 14), dtype=np.float32),
    )
    mv_frames = list(
        ModelViewFilm(
            rec,
            ActionCurveView(rec, fps=10),
            RunLabel("MuJoCo", "Nimbus"),
            fps=10,
            history_horizon_seconds=1.0,
            prediction_horizon_seconds=3.0,
        ).frames(every=5)
    )
    assert len(mv_frames) >= 2
    mv_joined = "\n".join(captured_labels)
    assert "+3.00s horizon" in mv_joined and "+3.00s / +3.0s" in mv_joined
