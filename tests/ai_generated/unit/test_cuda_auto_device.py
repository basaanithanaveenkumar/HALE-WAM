"""Tests for automatic CUDA device resolution and DataLoader CUDA fork safety."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from hale_core.config.load import load_yaml_tree, validate_config
from torch.utils.data import DataLoader, IterableDataset

from Navik_VLA.data.camera import GeoCalibEstimator
from Navik_VLA.cli.profile import parse_args as parse_profile_args
from Navik_VLA.core.config.sections.benchmark import DroidCompareConfig
from Navik_VLA.core.config.sections.vita import VitaToyConfig
from Navik_VLA.data.datasets.hf_streaming import _dataloader_perf_kwargs
from Navik_VLA.core.device import resolve_device
from Navik_VLA.rl.algorithms.grpo_trainer import GRPOTrainer
from Navik_VLA.rl.algorithms.ppo_trainer import PPOTrainer
from Navik_VLA.rl.bc.bc_trainer import BCTrainer
from Navik_VLA.rl.config import BCConfig, GRPOConfig, PPOConfig, RLConfigReader
from Navik_VLA.rl.rollout import Episode
from Navik_VLA.simulation.assets import MenagerieAssets
from Navik_VLA.simulation.bimanual.datagen.demo_dataset import DemoDataset
from Navik_VLA.visualization.epoch_visualizer import EpochVisualizer, _default_device
from Navik_VLA.visualization.meanflow.ring_of_blobs import RingOfBlobs
from Navik_VLA.visualization.meanflow.toy_flows import ToyFlows

ROOT = Path(__file__).resolve().parents[3]


def test_epoch_visualizer_default_device_matches_resolve_device() -> None:
    assert _default_device() == resolve_device("auto")


def test_profile_cli_defaults_to_auto_device(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", ["hale-wam-profile"])
    args = parse_profile_args()
    assert args.device == str(resolve_device("auto"))


def test_rl_and_vita_and_droid_configs_default_to_auto_device() -> None:
    rl_cfg = RLConfigReader().read(ROOT / "configs" / "rl_mujoco" / "base.yaml")
    assert rl_cfg.train.device == "auto"

    vita_cfg = validate_config(load_yaml_tree(ROOT / "configs" / "vita" / "toy.yaml"), VitaToyConfig)
    assert vita_cfg.device == "auto"

    droid_cfg = validate_config(
        load_yaml_tree(ROOT / "configs" / "droid" / "droid_compare.yaml"), DroidCompareConfig
    )
    assert droid_cfg.score_device == "auto"
    assert droid_cfg.devices == ["gpu", "cpu"]


def test_dataloader_uses_spawn_when_cuda_in_workers(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    kw = _dataloader_perf_kwargs(num_workers=4, cuda_in_workers=True)
    assert kw["multiprocessing_context"] == "spawn"
    assert kw["pin_memory"] is True

    kw_no_cuda = _dataloader_perf_kwargs(num_workers=4, cuda_in_workers=False)
    assert "multiprocessing_context" not in kw_no_cuda


def test_geocalib_falls_back_to_cpu_on_forked_cuda_error(monkeypatch) -> None:
    class _ForkFailingModel:
        def __init__(self) -> None:
            self.moved_to: list[str] = []

        def to(self, device):
            dev = torch.device(device)
            self.moved_to.append(dev.type)
            if dev.type == "cuda":
                raise RuntimeError(
                    "Cannot re-initialize CUDA in forked subprocess. To use CUDA with multiprocessing, "
                    "you must use the 'spawn' start method"
                )
            return self

    monkeypatch.setattr("Navik_VLA.data.camera.geocalib_estimator.resolve_device", lambda _: torch.device("cuda"))
    fake = _ForkFailingModel()
    estimator = GeoCalibEstimator(weights="pinhole", device=None, model=fake)
    assert estimator.device.type == "cpu"
    assert fake.moved_to == ["cuda", "cpu"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_rl_trainers_and_toy_flows_run_automatically_on_cuda(tmp_path) -> None:
    obs = np.random.default_rng(0).standard_normal((64, 6)).astype(np.float32)
    demos = DemoDataset(obs, 0.5 * obs[:, :4], np.array([64]))
    actor, critic = BCTrainer(BCConfig(epochs=2)).train(demos)
    assert next(actor.parameters()).device.type == "cuda"
    assert next(critic.parameters()).device.type == "cuda"

    ep_obs = obs[:8]
    with torch.no_grad():
        dist = actor.distribution(torch.from_numpy(ep_obs).cuda())
        act = dist.sample()
        lp = dist.log_prob(act).sum(-1).cpu().numpy().astype(np.float32)
    ep = Episode(
        ep_obs,
        obs[8],
        act.cpu().numpy().astype(np.float32),
        lp,
        np.ones(8, dtype=np.float32),
        False,
    )
    ppo = PPOTrainer(actor, critic, pool=None, config=PPOConfig(epochs=1, batch_size=4))
    _, clip_frac = ppo.update([ep, ep], train_actor=True)
    assert np.isfinite(clip_frac)

    grpo = GRPOTrainer(
        actor,
        pool=None,
        config=GRPOConfig(epochs=1, batch_size=4, group_size=4, checkpoint=str(tmp_path / "g.pt")),
    )
    ref_kl, clip_frac = grpo.update([ep, ep, ep, ep])
    assert np.isfinite(ref_kl) and np.isfinite(clip_frac)

    flows = ToyFlows(RingOfBlobs(), iterations=5, seed=0)
    assert flows.device.type == "cuda"
    noise = torch.randn(4, 2)
    assert flows.walk_flow_matching(noise, 2).shape == (3, 4, 2)
    assert flows.walk_mean_flow(noise, 2).shape == (3, 4, 2)


class _GeoCalibSpawnProbeDataset(IterableDataset):
    """Top-level IterableDataset verifying GeoCalib initializes CUDA inside spawned workers."""

    def __iter__(self):
        estimator = GeoCalibEstimator(weights="pinhole", device=None)
        frames = np.full((1, 64, 64, 3), 128, dtype=np.uint8)
        cal = estimator.estimate_session(frames, out_size=64)
        yield {"device": str(estimator.device), "intrinsics": cal.intrinsics}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_geocalib_runs_on_cuda_inside_spawned_dataloader_workers() -> None:
    # Touch CUDA in the parent process first, reproducing hale-wam-train's exact sequence.
    _ = torch.zeros(1, device="cuda")
    loader = DataLoader(
        _GeoCalibSpawnProbeDataset(),
        batch_size=1,
        num_workers=2,
        **_dataloader_perf_kwargs(2, persistent_workers=False, cuda_in_workers=True),
    )
    batch = next(iter(loader))
    assert batch["device"] == ["cuda"]
    assert batch["intrinsics"].shape == (1, 3, 3)


def test_menagerie_assets_resolve_from_any_working_directory(tmp_path, monkeypatch) -> None:
    expected = ROOT / "ext_pkgs" / "mujoco_menagerie" / "aloha" / "scene.xml"
    if not expected.is_file():
        pytest.skip("mujoco_menagerie submodule not initialized")
    monkeypatch.chdir(tmp_path)
    resolved = MenagerieAssets.resolve("ext_pkgs/mujoco_menagerie/aloha/scene.xml")
    assert resolved.resolve() == expected.resolve()


def test_epoch_visualizer_captures_aloha_baseline_headless() -> None:
    expected = ROOT / "ext_pkgs" / "mujoco_menagerie" / "aloha" / "scene.xml"
    if not expected.is_file():
        pytest.skip("mujoco_menagerie submodule not initialized")
    viz = EpochVisualizer(rollout_steps=3)
    viz.capture_baseline(model_name="HALE-WAM")
    assert viz._baseline_recording is not None
    assert len(viz._baseline_recording.frames) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_dit_block_jvp_avoids_multi_gb_allocation() -> None:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from Navik_VLA.nn.blocks.dit_block import DiTBlock

    block = DiTBlock(hidden_size=1024, num_heads=16, mlp_ratio=4.0, dropout=0.0).cuda().eval()
    x = torch.randn(5, 196, 1024, device="cuda")
    dx = torch.randn_like(x)
    c = torch.randn(5, 1024, device="cuda")
    dc = torch.randn_like(c)

    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        y, dy = torch.func.jvp(block, (x, c), (dx, dc))
    peak_mb = (torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()) / 1e6
    assert y.shape == x.shape and dy.shape == x.shape
    assert torch.isfinite(y).all() and torch.isfinite(dy).all()
    assert peak_mb < 400.0, f"DiTBlock JVP spiked by {peak_mb:.1f} MB"


def test_session_calibration_cache_runs_once_per_session() -> None:
    from Navik_VLA.data.camera import CameraCalibration, SessionCalibrationCache

    class _CountingEstimator:
        def __init__(self) -> None:
            self.calls = 0

        def estimate_session(self, frames: np.ndarray, out_size: int) -> CameraCalibration:
            self.calls += 1
            return CameraCalibration(
                intrinsics=torch.eye(3) * float(self.calls),
                cam_to_ego=torch.eye(4).repeat(frames.shape[0], 1, 1),
                source="geocalib",
            )

    est = _CountingEstimator()
    cache = SessionCalibrationCache(weights="pinhole", device="cpu", img_size=8, estimator=est)

    batch1 = {
        "images": torch.zeros(2, 3, 3, 8, 8),
        "image_mask": torch.ones(2, 3, dtype=torch.long),
        "session_key": [("clip_a.mp4", 0.0, 1.0), ("clip_a.mp4", 0.0, 1.0)],
    }
    out1 = cache.attach_to_batch(batch1)
    assert est.calls == 1
    assert out1["intrinsics"].shape == (2, 3, 3, 3)
    assert out1["cam_to_ego"].shape == (2, 3, 4, 4)
    assert cache.num_cached_sessions == 1

    # Same session again -> cache hit (no extra GeoCalib call).
    batch2 = {
        "images": torch.zeros(1, 3, 3, 8, 8),
        "image_mask": torch.ones(1, 3, dtype=torch.long),
        "session_key": [("clip_a.mp4", 0.0, 1.0)],
    }
    out2 = cache.attach_to_batch(batch2)
    assert est.calls == 1
    assert torch.equal(out2["intrinsics"][0], out1["intrinsics"][0])

    # New session -> exactly one more call.
    batch3 = {
        "images": torch.zeros(1, 3, 3, 8, 8),
        "image_mask": torch.ones(1, 3, dtype=torch.long),
        "session_key": [("clip_b.mp4", 1.0, 2.0)],
    }
    cache.attach_to_batch(batch3)
    assert est.calls == 2
    assert cache.num_cached_sessions == 2

    cache.release()
    assert cache.is_released


def test_session_calibration_cache_precalibrates_and_releases_before_training() -> None:
    from Navik_VLA.data.camera import CameraCalibration, SessionCalibrationCache

    class _CountingEstimator:
        def __init__(self) -> None:
            self.calls = 0

        def estimate_session(self, frames: np.ndarray, out_size: int) -> CameraCalibration:
            self.calls += 1
            return CameraCalibration(
                intrinsics=torch.eye(3) * float(self.calls),
                cam_to_ego=torch.eye(4).repeat(frames.shape[0], 1, 1),
                source="geocalib",
            )

    class _FakeDataset:
        def iter_session_frames(self):
            yield ("s1.mp4", 0.0, 1.0), torch.zeros(3, 8, 8)
            yield ("s1.mp4", 0.0, 1.0), torch.zeros(3, 8, 8)  # duplicate session
            yield ("s2.mp4", 1.0, 2.0), torch.zeros(3, 8, 8)

    est = _CountingEstimator()
    cache = SessionCalibrationCache(weights="pinhole", device="cpu", img_size=8, estimator=est)
    count = cache.precalibrate_dataset(_FakeDataset(), release_after=True)
    assert count == 2
    assert est.calls == 2
    assert cache.is_released  # GeoCalib unloaded from VRAM before training begins

    # Cache hit works after release with no estimator in memory.
    hit = cache.attach_to_batch(
        {
            "images": torch.zeros(1, 3, 3, 8, 8),
            "image_mask": torch.ones(1, 3, dtype=torch.long),
            "session_key": [("s1.mp4", 0.0, 1.0)],
        }
    )
    assert "intrinsics" in hit and "cam_to_ego" in hit
    assert torch.equal(hit["intrinsics"][0, 0], torch.eye(3))

    # Cache miss after release skips gracefully without reloading GeoCalib.
    miss = cache.attach_to_batch(
        {
            "images": torch.zeros(1, 3, 3, 8, 8),
            "image_mask": torch.ones(1, 3, dtype=torch.long),
            "session_key": [("unknown.mp4", 2.0, 3.0)],
        }
    )
    assert "intrinsics" not in miss


def test_egocentric_dataset_defers_geocalib_when_disabled_in_workers() -> None:
    from Navik_VLA.data.datasets.hf_streaming.egocentric_dataset import StreamingEgocentricDataset
    from Navik_VLA.data.datasets.hf_streaming.hf_streaming_config import HFStreamingConfig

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
        all_moments=False,
        camera_source="auto",
    )
    ds.run_geocalib_in_workers = False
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

    frames = [torch.zeros(3, 8, 8) for _ in range(20)]
    ep_rows = [{"action": [0.0] * 4, "observation.hands.ee": [0.0] * 4} for _ in range(20)]
    samples = list(ds._action_episode_windows(frames, ep_rows, "task", session_key=("v", 0.0, 1.0)))
    assert len(samples) == 1
    assert ds._geocalib is None
    assert "intrinsics" not in samples[0]
    assert samples[0]["session_key"] == ("v", 0.0, 1.0)

