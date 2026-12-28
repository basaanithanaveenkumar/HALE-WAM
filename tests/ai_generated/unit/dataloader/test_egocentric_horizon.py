"""Unit tests for unified time horizons, native intrinsics, language filtering, and multi-state history."""

from __future__ import annotations

import numpy as np
import torch

from Halo_VLA.core.config import HaloVLMConfig
from Halo_VLA.core.config.run_config import load_vla_config
from Halo_VLA.data.datasets.hf_streaming.egocentric_dataset import StreamingEgocentricDataset
from Halo_VLA.data.datasets.hf_streaming.hf_streaming_config import HFStreamingConfig
from Halo_VLA.data.datasets.hf_streaming.hf_streaming_dataset import StreamingRobotDataset
from Halo_VLA.data.datasets.horizon_sampler import HorizonWindowSampler
from Halo_VLA.data.datasets.simulation_bc_dataset import build_simulation_bc_dataloader
from Halo_VLA.nn.models.consistency import DepthActionConsistency
from Halo_VLA.rl.config.trunk_config import TrunkConfig
from Halo_VLA.rl.policy.hale_trunk import HaleTrunk
from Halo_VLA.training.train_arg_parser import parse_args
from Halo_VLA.visualization.epoch_visualizer import EpochVisualizer


def _egocentric_dataset(
    *,
    prediction_horizon_seconds: float | None = 3.0,
    history_horizon_seconds: float | None = 1.0,
    stride_horizon_seconds: float | None = 1.0,
    fps: float | None = 15.0,
    frame_stride: int = 8,
    all_moments: bool = False,
    camera_source: str = "none",
    img_size: int = 224,
) -> StreamingEgocentricDataset:
    ds = object.__new__(StreamingEgocentricDataset)
    ds.cfg = HFStreamingConfig(
        repo_id="dummy",
        img_size=img_size,
        num_sample_frames=3,
        num_predict_frames=5,
        frame_stride=frame_stride,
        prediction_horizon_seconds=prediction_horizon_seconds,
        history_horizon_seconds=history_horizon_seconds,
        stride_horizon_seconds=stride_horizon_seconds,
        action_horizon=16,
        action_dim=4,
        state_dim=4,
        all_moments=all_moments,
        camera_source=camera_source,
    )
    ds._fps = fps
    ds._video_hw = (360, 640)
    ds._video_hw_from_meta = True
    ds._has_intrinsics_column = None
    ds._captions = {}
    ds._geocalib = None
    ds._session_calibrations = {}
    ds._image_tok = "<image>"
    ds._state_tok = "<state>"
    ds._world_video_tok = "<wv>"
    ds._action_tok = "<act>"
    from Halo_VLA.core.prompts import get_prompt_template

    ds.prompt_template = get_prompt_template("chatml")
    ds.pad_token_id = 0
    ds.action_vocab = None
    ds._seen_prompts: list[str] = []

    def _capture_tokenise(user: str, assistant: str):
        ds._seen_prompts.append(user)
        return (
            torch.zeros(4, dtype=torch.int64),
            torch.ones(4, dtype=torch.int64),
            torch.zeros(4, dtype=torch.int64),
        )

    ds._tokenise_cached = _capture_tokenise
    return ds


def test_horizon_window_sampler_15fps_and_10hz() -> None:
    s15 = HorizonWindowSampler(
        fps=15.0,
        prediction_horizon_seconds=3.0,
        history_horizon_seconds=1.0,
        stride_horizon_seconds=1.0,
        num_sample_frames=3,
        num_predict_frames=5,
        action_horizon=16,
    )
    # 10 s @ 15 fps = 150 frames -> anchors at 0, 1, ..., 7 s (8 windows).
    assert s15.anchors(150, require_full_horizon=True) == [0, 15, 30, 45, 60, 75, 90, 105]
    assert s15.anchors(45, require_full_horizon=True) == [0]
    assert s15.anchors(44, require_full_horizon=True) == []
    assert s15.anchors(44, require_full_horizon=False) == [0]
    assert s15.history_indices(45, 150) == [30, 37, 45]
    assert s15.future_indices(45, 150) == [54, 63, 72, 81, 90]
    assert s15.frame_action_steps() == (2, 5, 9, 12, 15)

    s10 = HorizonWindowSampler(
        fps=10.0,
        prediction_horizon_seconds=3.0,
        history_horizon_seconds=1.0,
        stride_horizon_seconds=1.0,
        num_sample_frames=3,
        num_predict_frames=5,
        action_horizon=16,
    )
    assert s10.anchors(100, require_full_horizon=True) == [0, 10, 20, 30, 40, 50, 60, 70]
    assert s10.history_indices(30, 100) == [20, 25, 30]
    assert s10.future_indices(30, 100) == [36, 42, 48, 54, 60]


def test_egocentric_sliding_windows_multi_state_and_native_intrinsics(monkeypatch) -> None:
    ds = _egocentric_dataset(
        prediction_horizon_seconds=3.0,
        history_horizon_seconds=1.0,
        stride_horizon_seconds=1.0,
        fps=15.0,
        camera_source="auto",
        img_size=224,
    )

    def _forbid_geocalib(*_args, **_kwargs):
        raise AssertionError("GeoCalib must not be called when observation.intrinsics is present")

    monkeypatch.setattr(ds, "_session_calibration", _forbid_geocalib)
    frames = [torch.full((3, 8, 8), float(i)) for i in range(150)]
    intr = [343.53, 344.27, 322.23, 179.90, 0.0, 0.0, 0.0, 0.0]
    ep_rows = [
        {
            "action": [float(i)] * 4,
            "observation.hands.ee": [float(i)] * 4,
            "observation.intrinsics": intr,
        }
        for i in range(150)
    ]

    samples = list(ds._action_episode_windows(frames, ep_rows, "pick up cup"))
    assert len(samples) == 8
    anchors = [float(s["images"][-1, 0, 0, 0].item()) for s in samples]
    assert anchors == [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 105.0]

    # Anchor 45 has full 1 s history (3 frames + 3 states) and 3 s future + actions.
    s3 = samples[3]
    assert (s3["images"][:, 0, 0, 0] - 45.0).tolist() == [-15.0, -8.0, 0.0]
    assert s3["states"].shape == (3, 4)
    assert (s3["states"][:, 0] - 45.0).tolist() == [-15.0, -8.0, 0.0]
    assert torch.equal(s3["state_mask"], torch.ones(3, dtype=torch.long))
    assert ds._seen_prompts[3].count("<state>") == 3
    assert (s3["future_frames"][:, 0, 0, 0] - 45.0).tolist() == [9.0, 18.0, 27.0, 36.0, 45.0]
    expected_actions = 45.0 + torch.arange(16, dtype=torch.float32) * (45.0 / 16.0)
    torch.testing.assert_close(s3["actions"][:, 0], expected_actions, atol=1e-5, rtol=0.0)
    assert torch.equal(s3["action_mask"], torch.ones(16, dtype=torch.long))

    # Rescaled 640x360 -> 224x224 intrinsics with identity cam_to_ego.
    k = s3["intrinsics"]
    assert k.shape == (3, 3, 3)
    assert torch.isclose(k[0, 0, 0], torch.tensor(343.53 * 224.0 / 640.0), atol=1e-4)
    assert torch.isclose(k[0, 1, 1], torch.tensor(344.27 * 224.0 / 360.0), atol=1e-4)
    assert torch.isclose(k[0, 0, 2], torch.tensor(322.23 * 224.0 / 640.0), atol=1e-4)
    assert torch.isclose(k[0, 1, 2], torch.tensor(179.90 * 224.0 / 360.0), atol=1e-4)
    assert torch.equal(s3["cam_to_ego"], torch.eye(4).expand(3, 4, 4))


def test_legacy_spacing_when_prediction_horizon_is_none() -> None:
    ds = _egocentric_dataset(
        prediction_horizon_seconds=None,
        history_horizon_seconds=None,
        stride_horizon_seconds=None,
        fps=15.0,
        frame_stride=8,
    )
    frames = [torch.full((3, 8, 8), float(i)) for i in range(80)]
    ep_rows = [{"action": [float(i)] * 4, "observation.hands.ee": [0.0] * 4} for i in range(80)]

    samples = list(ds._action_episode_windows(frames, ep_rows, "task"))
    assert len(samples) == 1
    sample = samples[0]
    t = float(sample["images"][-1, 0, 0, 0].item())
    fut_offsets = (sample["future_frames"][:, 0, 0, 0] - t).tolist()
    assert fut_offsets == [8.0 * (j + 1) for j in range(5)]
    assert sample["states"].shape == (1, 4)
    assert ds._seen_prompts[0].count("<state>") == 1


def test_simulation_bc_horizon_alignment_and_consistency(monkeypatch) -> None:
    class _Tok:
        pad_token = "<pad>"
        eos_token = "</s>"
        pad_token_id = 0
        unk_token_id = 0

        def __init__(self) -> None:
            self.vocab = {"<pad>": 0, "</s>": 1, "<image>": 2, "<state>": 3, "<halo_action>": 4, "<halo_world_video>": 5}

        def get_vocab(self):
            return dict(self.vocab)

        def convert_tokens_to_ids(self, tok: str):
            return self.vocab.get(tok, 0)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            import re

            tokens = re.findall(r"<\|[^|>]+\|>|<[^>]+>|[^\s<]+", text)
            return [self.vocab.setdefault(w, len(self.vocab)) for w in tokens] or [1]

        def __call__(self, text: str, *, max_length: int = 256, truncation: bool = True, return_tensors: str | None = None, **_kwargs):
            ids = self.encode(text)
            if truncation:
                ids = ids[:max_length]
            mask = [1] * len(ids)
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor([ids], dtype=torch.long),
                    "attention_mask": torch.tensor([mask], dtype=torch.long),
                }
            return {"input_ids": ids, "attention_mask": mask}

    tok = _Tok()
    seen_users: list[str] = []

    def _setup(self, tokenizer) -> None:
        from Halo_VLA.core.prompts import get_prompt_template

        self.tokenizer = tok
        self.pad_token_id = 0
        self._image_tok = "<image>"
        self._action_tok = "<halo_action>"
        self._state_tok = "<state>"
        self._world_video_tok = "<halo_world_video>"
        self.prompt_template = get_prompt_template("chatml")
        self.action_vocab = None

    monkeypatch.setattr(StreamingRobotDataset, "_setup_tokenizer", _setup)

    loader = build_simulation_bc_dataloader(
        batch_size=1,
        tokenizer=tok,
        img_size=32,
        max_seq_len=160,
        action_dim=14,
        state_dim=14,
        num_sample_frames=3,
        num_predict_frames=5,
        frame_stride=5,
        prediction_horizon_seconds=3.0,
        history_horizon_seconds=1.0,
        stride_horizon_seconds=1.0,
        action_horizon=16,
        max_samples=2,
        action_tokens=False,
    )
    orig_build = loader.dataset._build_phase_text

    def _capture(task, phase, num_images, action_text="", num_states=1):
        u, a = orig_build(task, phase, num_images, action_text, num_states=num_states)
        seen_users.append(u)
        return u, a

    monkeypatch.setattr(loader.dataset, "_build_phase_text", _capture)
    batch = next(iter(loader))

    assert batch["images"].shape == (1, 3, 3, 32, 32)
    assert batch["states"].shape == (1, 3, 14)
    assert torch.equal(batch["state_mask"], torch.ones(1, 3, dtype=torch.long))
    assert batch["actions"].shape == (1, 16, 14)
    assert batch["actions"].abs().max().item() <= 1.0 + 1e-6
    assert seen_users[0].count("<state>") == 3

    tree, rigs, action_scale = loader.dataset.consistency_metadata(32)
    dt_steps = 3.0 * 10.0 / 16.0
    term = DepthActionConsistency(
        tree,
        rigs,
        frame_stride=5,
        chunk_size=16,
        warmup_steps=0,
        ramp_steps=1,
        action_mode="delta",
        action_scale=action_scale * dt_steps,
        frame_action_steps=(2, 5, 9, 12, 15),
    )
    assert [term.action_step(f) for f in range(5)] == [2, 5, 9, 12, 15]
    rows = torch.tensor([[0, 0, f] for f in range(5)], dtype=torch.long)
    loss, info = term(
        depth_predicted=batch["depth_now"][:, 0].expand(5, 1, 32, 32),
        rows=rows,
        actions=batch["actions"],
        flow_time=torch.ones(1),
        states=batch["joint_states"],
        depth_now=batch["depth_now"],
        depth_true=batch["depth_now"].unsqueeze(2).expand(1, 1, 5, 1, 32, 32),
        offsets=batch["joint_offsets"],
    )
    assert torch.isfinite(loss)
    assert "consistency" in info


def test_hale_trunk_and_visualizer_multi_state_history() -> None:
    def_cfg = HaloVLMConfig()
    trunk_cfg = TrunkConfig(img_size=32, patch_size=8, emb_dim=32, num_layers=1, num_heads=2)
    prompt = (
        torch.tensor(
            [
                def_cfg.image_token_id,
                def_cfg.image_token_id,
                def_cfg.image_token_id,
                def_cfg.state_token_id,
                def_cfg.state_token_id,
                def_cfg.state_token_id,
                def_cfg.action_token_id,
            ]
        ),
        torch.ones(7, dtype=torch.long),
    )
    trunk = HaleTrunk(trunk_cfg, state_dim=14, prompt=prompt).eval()
    assert trunk.num_states == 3
    assert trunk.feature_dim == 32 + 14

    imgs = torch.randint(0, 255, (2, 3, 32, 32, 3), dtype=torch.uint8)
    with torch.no_grad():
        out_2d = trunk(imgs, torch.randn(2, 14))
        out_3d = trunk(imgs, torch.randn(2, 3, 14))
    assert out_2d.shape == (2, 46) and torch.isfinite(out_2d).all()
    assert out_3d.shape == (2, 46) and torch.isfinite(out_3d).all()

    class _DummyModel:
        config = HaloVLMConfig(state_dim=14)

    encoded = EpochVisualizer._encode_aloha_state(
        [np.ones(14, dtype=np.float32) * i for i in range(3)], _DummyModel(), torch.device("cpu")
    )
    assert encoded.shape == (1, 3, 14)


def test_parse_captions_and_language_filtering() -> None:
    assert StreamingEgocentricDataset._parse_captions(
        {"0": {"instruction": " fold shirt "}, "1": {"caption": ""}, "2": {"task": "pour water"}}
    ) == {0: "fold shirt", 2: "pour water"}

    assert StreamingEgocentricDataset._parse_captions(
        {"3": " cut paper ", "4": "   ", 5: "open box"}
    ) == {3: "cut paper", 5: "open box"}

    assert StreamingEgocentricDataset._parse_captions(
        [
            {"episode_index": 7, "description": " tighten bolt "},
            {"episode_index": 8, "instruction": " "},
            {"missing_index": "ignored"},
        ]
    ) == {7: "tighten bolt"}

    ds = _egocentric_dataset()
    ds._captions = {1: "from captions"}
    lookup = {9: "from lookup"}
    assert ds._episode_instruction({"episode_index": 1, "tasks": ["from ep"]}, [{"task_index": 9}], lookup) == "from captions"
    assert ds._episode_instruction({"episode_index": 2, "tasks": [" from ep "]}, [{"task_index": 9}], lookup) == "from ep"
    assert ds._episode_instruction({"episode_index": 3, "tasks": ["  "]}, [{"task_index": 9}], lookup) == "from lookup"
    assert ds._episode_instruction({"episode_index": 4, "tasks": []}, [{"task_index": 99}], lookup) is None
    assert ds._episode_instruction({"episode_index": 5}, [], lookup) is None


def test_config_and_cli_defaults() -> None:
    pre = load_vla_config("configs/nimbus/pretrain.yaml").train_arguments()
    mid = load_vla_config("configs/nimbus/midtrain.yaml").train_arguments()
    for cfg in (pre, mid):
        assert cfg["prediction_horizon_seconds"] == 3.0
        assert cfg["history_horizon_seconds"] == 1.0
        assert cfg["stride_horizon_seconds"] == 1.0
    assert pre["hf_repo_id"] == "arete-robotics/egocentric-10k-actions-sample"

    cli = parse_args([])
    assert cli.prediction_horizon_seconds == 3.0
    assert cli.history_horizon_seconds == 1.0
    assert cli.stride_horizon_seconds == 1.0
