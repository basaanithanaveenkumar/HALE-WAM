"""Unit tests for VlmPpoPipeline policy freezing and gripper offset wiring (CPU-only)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from Navik_VLA.rl.pipelines.vlm_ppo_pipeline import VlmPpoPipeline
from Navik_VLA.rl.vlm_reward.reward_judge import RewardJudge


class _StopAfterPool(Exception):
    """Sentinel raised once JudgedRolloutPool constructor arguments are captured."""


class _DummyJudge(RewardJudge):
    def score(self, frames, lifts):
        import numpy as np

        return np.zeros(len(frames), dtype=np.float32)


class _FakeTrunk(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)
        self.model_config = SimpleNamespace(img_size=32, num_cameras=1)
        self.num_sample_frames = 1
        self.num_states = 1
        self.feature_dim = 4
        self.vlm = object()


class _FakeActor(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flow_decoder = torch.nn.Linear(4, 2)
        self.log_std = torch.nn.Parameter(torch.zeros(2))
        self.last_pretrained_lora: bool | None = None

    def restore_trainable_adapters(self, pretrained_lora: bool) -> None:
        self.last_pretrained_lora = pretrained_lora
        trainable = not pretrained_lora
        self.flow_decoder.requires_grad_(trainable)
        self.log_std.requires_grad_(trainable)


def _make_config(tmp_path: Path, offset: tuple[float, float, float] = (0.01, -0.02, 0.03)):
    """Build a minimal config namespace matching fields accessed by load_policy/train."""
    return SimpleNamespace(
        device="cpu",
        seed=0,
        output_dir=str(tmp_path),
        init_from=None,
        pretrain=SimpleNamespace(checkpoint=str(tmp_path / "missing_bc.pt")),
        algorithm="ppo",
        algo="ppo",
        ppo=SimpleNamespace(seed=42),
        eval_first_seed=0,
        eval_episodes=1,
        rl=SimpleNamespace(
            epochs=1,
            episodes_per_epoch=1,
            eval_seeds=[0],
            train_seeds=[1],
            lr=1e-4,
            save_every=1,
            checkpoint=None,
            init_from=None,
            algorithm="ppo",
        ),
        judge=SimpleNamespace(
            every_steps=1,
            baseline_score=0.0,
            progress_weight=0.0,
        ),
        viz=SimpleNamespace(
            gripper_init_offset=list(offset),
            enabled=False,
        ),
        task=SimpleNamespace(
            name="dummy_task",
            instruction="lift the bar",
            max_steps=2,
        ),
        logging=SimpleNamespace(
            tensorboard=False,
            gpu_monitor=False,
        ),
    )


class TestVlmPpoPipeline:
    """Verify trunk freezing in load_policy() and gripper offset forwarding in train()."""

    def test_load_policy_freezes_trunk_and_keeps_actor_trainable(
        self, tmp_path: Path
    ) -> None:
        cfg = _make_config(tmp_path)
        pipeline = VlmPpoPipeline(cfg, judge=_DummyJudge(), tokenizer=object())
        fake_trunk = _FakeTrunk()
        fake_actor = _FakeActor()

        assert all(p.requires_grad for p in fake_trunk.parameters())
        assert all(p.requires_grad for p in fake_actor.flow_decoder.parameters())
        assert fake_actor.log_std.requires_grad is True

        with (
            patch.object(pipeline, "new_policy", return_value=(fake_trunk, fake_actor)),
            patch.object(pipeline, "_apply_sim_calibration"),
        ):
            trunk, actor = pipeline.load_policy()

        assert all(not p.requires_grad for p in trunk.parameters())
        assert all(p.requires_grad for p in actor.flow_decoder.parameters())
        assert actor.log_std.requires_grad is True
        assert actor.last_pretrained_lora is False

    def test_train_passes_default_gripper_offset_to_judged_rollout_pool(
        self, tmp_path: Path
    ) -> None:
        expected_offset = (0.015, -0.025, 0.035)
        cfg = _make_config(tmp_path, offset=expected_offset)
        pipeline = VlmPpoPipeline(cfg, judge=_DummyJudge(), tokenizer=object())
        fake_trunk = _FakeTrunk()
        fake_actor = _FakeActor()
        captured_kwargs: dict = {}

        def fake_pool_ctor(*args, **kwargs):
            captured_kwargs.update(kwargs)
            raise _StopAfterPool()

        with (
            patch.object(pipeline, "load_policy", return_value=(fake_trunk, fake_actor)),
            patch.object(pipeline, "_tb_writer", return_value=None),
            patch(
                "Navik_VLA.rl.pipelines.vlm_ppo_pipeline.JudgedRolloutPool",
                side_effect=fake_pool_ctor,
            ),
            patch("Navik_VLA.rl.pipelines.vlm_ppo_pipeline.GpuUtilizationMonitor"),
            patch("Navik_VLA.rl.pipelines.vlm_ppo_pipeline.log_module_parameters"),
        ):
            with pytest.raises(_StopAfterPool):
                pipeline.train()

        assert captured_kwargs["default_gripper_offset"] == expected_offset
