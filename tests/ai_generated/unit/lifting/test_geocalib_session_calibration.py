"""Tests for session-level GeoCalib calibration and its wiring into NavikVLM's lifter."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from Navik_VLA.data.camera import GeoCalibEstimator
from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.data.datasets.hf_streaming.hf_streaming_config import HFStreamingConfig
from Navik_VLA.data.datasets.hf_streaming.egocentric_dataset import StreamingEgocentricDataset
from Navik_VLA.nn.models.navik_vla import NavikVLM
from Navik_VLA.training.training_step.navik_vla_training_step import NavikVLATrainingStep


class _FakeCamera:
    def __init__(self, focal):
        self.f = torch.tensor([focal], dtype=torch.float32)  # [B, 2]


class _FakeGravity:
    def __init__(self, up):
        self.vec3d = torch.tensor([up], dtype=torch.float32)  # [B, 3]


class _FakeGeoCalib:
    """Returns one (focal, up) pair per calibrate call and counts the calls."""

    def __init__(self):
        self.calls = 0

    def to(self, device):
        return self

    def calibrate(self, image):
        self.calls += 1
        n = self.calls
        return {
            "camera": _FakeCamera([300.0 + n * 10.0, 300.0 + n * 10.0]),
            "gravity": _FakeGravity([0.0, -1.0, 0.0]),
        }


def test_estimate_session_returns_one_lens_and_per_frame_poses() -> None:
    """Session calibration returns median focal and per-frame gravity poses."""
    fake = _FakeGeoCalib()
    estimator = GeoCalibEstimator(weights="pinhole", device="cpu", model=fake)
    frames = torch.full((3, 64, 128, 3), 128, dtype=torch.uint8).numpy()

    calibration = estimator.estimate_session(frames, out_size=32)

    assert fake.calls == 3
    assert calibration.source == "geocalib"
    assert calibration.intrinsics.shape == (3, 3)
    # Median focal is the second sample's 320 px, rescaled from 128 wide to 32 wide.
    assert torch.allclose(calibration.intrinsics[0, 0], torch.tensor(320.0 * 32 / 128))
    assert calibration.cam_to_ego.shape == (3, 4, 4)


def _tiny_cfg() -> NavikVLMConfig:
    return NavikVLMConfig(
        emb_dim=64,
        img_size=64,
        patch_size=16,
        vit_num_layers=1,
        vit_num_heads=4,
        vit_mlp_dim=64,
        dec_num_layers=1,
        dec_num_heads=4,
        dec_mlp_dim=64,
        use_moe=False,
        enable_visual_dit=False,
        action_dim=4,
        state_dim=4,
        action_chunk_size=4,
        action_hidden_dims=(64, 32),
        state_hidden_dims=(32, 64),
        flow_hidden_dim=128,
        flow_time_embed_dim=32,
        vision_freeze=True,
        lifting_type="simple_bev",
        lifting_channels=16,
        lifting_resolution=(4, 4, 2),
        lifting_num_layers=1,
        lifting_num_heads=4,
        gradient_checkpointing=False,
    )


def test_navikvlm_hands_per_frame_calibration_to_lifter(monkeypatch) -> None:
    """A batch calibration reaches the spatial lifter slice by frame, as [B, 1, 3, 3] / [B, 1, 4, 4]."""
    cfg = _tiny_cfg()
    model = NavikVLM(cfg)
    model.eval()
    captured: list[dict] = []
    original_lifter_forward = model.spatial_lifter.forward

    def spy(*args, **kwargs):
        captured.append(kwargs)
        return original_lifter_forward(*args, **kwargs)

    monkeypatch.setattr(model.spatial_lifter, "forward", spy)

    num_frames = 3
    images = torch.randn(1, num_frames, 3, 64, 64)
    input_ids = torch.tensor(
        [[cfg.image_token_id] * num_frames + [cfg.state_token_id, 10, 11, cfg.action_token_id]]
    )
    attention_mask = torch.ones_like(input_ids)
    states = torch.randn(1, 1, 4)
    intrinsics = torch.eye(3).repeat(1, num_frames, 1, 1)
    for i in range(num_frames):
        intrinsics[0, i] *= i + 1
    cam_to_ego = torch.eye(4).repeat(1, num_frames, 1, 1)

    model(images, input_ids, attention_mask, states, calibration={"intrinsics": intrinsics, "cam_to_ego": cam_to_ego})

    assert len(captured) == num_frames
    for i, kwargs in enumerate(captured):
        assert kwargs["intrinsics"].shape == (1, 1, 3, 3)
        assert kwargs["cam_to_ego"].shape == (1, 1, 4, 4)
        assert torch.equal(kwargs["intrinsics"], intrinsics[:, i : i + 1])


def _egocentric_dataset() -> StreamingEgocentricDataset:
    ds = object.__new__(StreamingEgocentricDataset)
    ds.cfg = HFStreamingConfig(
        repo_id="dummy",
        img_size=8,
        num_sample_frames=3,
        num_predict_frames=2,
        frame_stride=5,
        action_horizon=4,
        action_dim=4,
        state_dim=4,
        all_moments=True,
        camera_source="auto",
    )
    ds._geocalib = None
    ds._session_calibrations = {}
    ds._image_tok = "<image>"
    ds._state_tok = "<state>"
    ds._world_video_tok = "<wv>"
    ds._action_tok = "<act>"
    ds.pad_token_id = 0
    ds.action_vocab = None
    ds._tokenise_cached = lambda user, assistant: (
        torch.zeros(4, dtype=torch.int64),
        torch.ones(4, dtype=torch.int64),
        torch.zeros(4, dtype=torch.int64),
    )
    return ds


class _CountingEstimator:
    def __init__(self):
        self.calls = 0

    def estimate_session(self, frames, out_size):
        from Navik_VLA.data.camera.camera_calibration import CameraCalibration

        self.calls += 1
        return CameraCalibration(
            intrinsics=torch.eye(3),
            cam_to_ego=torch.eye(4).repeat(len(frames), 1, 1),
            source="geocalib",
        )


def test_loading_geocalib_suppresses_torch_jit_deprecation() -> None:
    """Importing GeoCalib does not leak its torch.jit.script FutureWarning."""
    import sys
    import warnings

    from Navik_VLA.data.camera import geocalib_estimator as geocalib_module

    saved = {
        name: module
        for name, module in sys.modules.items()
        if name == "geocalib" or name.startswith("geocalib.")
    }
    for name in saved:
        sys.modules.pop(name, None)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            assert geocalib_module._load_geocalib() is not None
        assert not any("torch.jit.script" in str(w.message) for w in caught)
    finally:
        for name in list(sys.modules):
            if name == "geocalib" or name.startswith("geocalib."):
                sys.modules.pop(name, None)
        sys.modules.update(saved)


def test_loading_geocalib_when_torch_jit_script_missing(monkeypatch) -> None:
    """GeoCalib still imports cleanly on PyTorch builds without ``torch.jit.script``."""
    import sys

    from Navik_VLA.data.camera import geocalib_estimator as geocalib_module

    saved = {
        name: module
        for name, module in sys.modules.items()
        if name == "geocalib" or name.startswith("geocalib.")
    }
    for name in saved:
        sys.modules.pop(name, None)
    monkeypatch.delattr(torch.jit, "script", raising=False)
    try:
        assert geocalib_module._load_geocalib() is not None
        assert not hasattr(torch.jit, "script")
    finally:
        for name in list(sys.modules):
            if name == "geocalib" or name.startswith("geocalib."):
                sys.modules.pop(name, None)
        sys.modules.update(saved)


def test_geocalib_estimator_uses_best_available_device(monkeypatch) -> None:
    """The egocentric loader lets GeoCalib resolve its device instead of pinning it to CPU."""
    ds = _egocentric_dataset()
    captured: dict[str, object] = {}

    class _FakeEstimator:
        def __init__(self, weights, device):
            captured["weights"] = weights
            captured["device"] = device

    monkeypatch.setattr("Navik_VLA.data.camera.GeoCalibEstimator", _FakeEstimator)
    assert isinstance(ds._geocalib_estimator(), _FakeEstimator)
    assert captured == {"weights": ds.cfg.geocalib_weights, "device": None}


def test_geocalib_runs_once_per_session() -> None:
    """GeoCalib runs once per session (over the frames windows need) and is cached per session key."""
    ds = _egocentric_dataset()
    estimator = _CountingEstimator()
    ds._geocalib = estimator
    length = 30
    frames = [torch.zeros(3, 8, 8) for _ in range(length)]
    ep_rows = [{"action": [0.0] * 4, "observation.hands.ee": [0.0] * 4} for _ in range(length)]

    samples = list(ds._action_episode_windows(frames, ep_rows, "task", session_key=("v", 0.0, 1.0)))
    assert estimator.calls == 1
    assert samples
    for sample in samples:
        assert sample["intrinsics"].shape == (3, 3, 3)
        assert sample["cam_to_ego"].shape == (3, 4, 4)

    list(ds._action_episode_windows(frames, ep_rows, "task", session_key=("v", 0.0, 1.0)))
    assert estimator.calls == 1


class _RecordingModel(nn.Module):
    """Stand-in NavikVLM that records the calibration passed to its forward."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(action_decoding="flow")
        self.seen = None
        self.param = nn.Parameter(torch.zeros(1))

    def forward(self, images, input_ids, attention_mask, states, image_mask=None, calibration=None):
        self.seen = calibration
        batch, length = input_ids.shape
        logits = self.param.new_zeros(batch, length, 4)
        return logits, self.param.new_zeros(batch, 1, 4), None, None

    def compute_flow_loss(self, action_hiddens, actions, action_mask):
        return self.param.new_zeros(())

    def compute_visual_prediction_loss(self, *args, **kwargs):
        return self.param.new_zeros(()), {}


def test_training_step_passes_batch_calibration_to_model() -> None:
    """A batch carrying intrinsics/cam_to_ego reaches the model as its calibration dict."""
    model = _RecordingModel()
    step = NavikVLATrainingStep(model)
    intrinsics = torch.eye(3).repeat(1, 3, 1, 1)
    cam_to_ego = torch.eye(4).repeat(1, 3, 1, 1)
    batch = {
        "images": torch.zeros(1, 3, 3, 8, 8),
        "input_ids": torch.zeros(1, 3, dtype=torch.long),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
        "labels": torch.zeros(1, 3, dtype=torch.long),
        "actions": torch.zeros(1, 2, 4),
        "action_mask": torch.ones(1, 2, dtype=torch.long),
        "states": torch.zeros(1, 1, 4),
        "intrinsics": intrinsics,
        "cam_to_ego": cam_to_ego,
    }

    step(batch)

    assert model.seen == {"intrinsics": intrinsics, "cam_to_ego": cam_to_ego}
