"""Unit tests for JudgedRolloutPool gripper offset propagation and reference lifecycle."""
from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from Navik_VLA.rl.vlm_reward.judged_rollout_pool import JudgedRolloutPool
from Navik_VLA.rl.vlm_reward.reward_judge import RewardJudge


class _RecordingJudge(RewardJudge):
    """Test double that logs set_reference_frames and score calls in order."""

    def __init__(self, fail_score: Exception | None = None) -> None:
        self.events: list[tuple[str, object]] = []
        self._fail_score = fail_score

    def set_reference_frames(self, frames: Sequence[np.ndarray] | None) -> None:
        if frames is None:
            self.events.append(("set_ref", None))
        else:
            self.events.append(("set_ref", [f.copy() for f in frames]))

    def score(self, frames: Sequence[np.ndarray], lifts: Sequence[float]) -> np.ndarray:
        self.events.append(("score", [f.copy() for f in frames]))
        if self._fail_score is not None:
            raise self._fail_score
        return np.full(len(frames), 0.5, dtype=np.float32)


class _FakeRenderer:
    """Minimal renderer fake supporting close()."""

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeTask:
    """Minimal ManipulationTask fake supporting renderer, offset, reset, step, and close."""

    def __init__(self, max_steps: int = 2) -> None:
        self.max_steps = max_steps
        self.success_threshold = 0.05
        self.step_count = 0
        self.data = SimpleNamespace(qpos=np.zeros(8, dtype=np.float64))
        self.gripper_offsets: list[tuple[float, float, float]] = []
        self.closed = False
        self.camera_names = ("front",)

    def new_renderer(self) -> _FakeRenderer:
        return _FakeRenderer()

    def apply_gripper_offset(self, offset: tuple[float, float, float]) -> None:
        self.gripper_offsets.append(tuple(offset))

    def reset(self, seed: int | None = None) -> np.ndarray:
        self.step_count = 0
        return np.zeros((16, 16, 3), dtype=np.uint8)

    def render(self, camera: str | None = None) -> np.ndarray:
        return np.full((16, 16, 3), min(255, self.step_count * 40), dtype=np.uint8)

    def state(self) -> np.ndarray:
        return np.zeros(4, dtype=np.float32)

    def lift(self) -> float:
        return float(self.step_count) * 0.01

    def bar_lift(self) -> float:
        return self.lift()

    def progress(self) -> float:
        return 0.0

    def step(self, action: np.ndarray) -> None:
        self.step_count += 1

    def close(self) -> None:
        self.closed = True


class _FakeTrunk:
    """Minimal HaleTrunk fake exposing attributes used during rollout setup."""

    model_config = SimpleNamespace(img_size=32, num_cameras=1)
    num_sample_frames = 1
    num_states = 1
    image_size = 16
    n_cameras = 1
    cameras = ("front",)
    n_history = 1
    history_len = 1
    state_dim = 4
    action_dim = 4
    feature_dim = 4

    def eval(self) -> _FakeTrunk:
        return self


class _FakeActor(torch.nn.Module):
    """Minimal deterministic actor returning zero-mean Normal action distributions."""

    def __init__(self) -> None:
        super().__init__()
        self._dummy = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))

    def distribution(self, features: torch.Tensor) -> torch.distributions.Normal:
        mean = torch.zeros((features.shape[0], 4), dtype=torch.float32, device=features.device)
        std = torch.full_like(mean, 0.1)
        return torch.distributions.Normal(mean, std)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.zeros((obs.shape[0], 4), dtype=torch.float32, device=obs.device)


def _make_pool(
    tasks_out: list[_FakeTask],
    judge: _RecordingJudge,
    *,
    every_steps: int = 1,
    default_gripper_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> JudgedRolloutPool:
    def _build_task() -> _FakeTask:
        task = _FakeTask(max_steps=2)
        tasks_out.append(task)
        return task

    return JudgedRolloutPool(
        task_builder=_build_task,
        trunk=_FakeTrunk(),
        judge=judge,
        every_steps=every_steps,
        device="cpu",
        default_gripper_offset=default_gripper_offset,
    )


class TestJudgedRolloutPoolGripperOffset:
    """Verify default_gripper_offset propagation and explicit override behavior."""

    def test_default_gripper_offset_propagates_when_none(self) -> None:
        tasks: list[_FakeTask] = []
        judge = _RecordingJudge()
        default_offset = (0.01, -0.02, 0.03)
        pool = _make_pool(tasks, judge, default_gripper_offset=default_offset)

        call_idx = 0

        def fake_observe(obs_tasks, history=None, state_history=None):
            nonlocal call_idx
            frames = [
                np.full((16, 16, 3), call_idx * 30 + i, dtype=np.uint8)
                for i in range(len(obs_tasks))
            ]
            call_idx += 1
            return frames, torch.zeros((len(obs_tasks), 4), dtype=torch.float32)

        with patch.object(pool, "_observe", side_effect=fake_observe):
            pool.collect(_FakeActor(), seeds=[1, 2], explore=False, gripper_offset=None)

        assert len(tasks) == 2
        for task in tasks:
            assert task.gripper_offsets[-1] == default_offset
        pool.close()
        assert pool.renderer.closed

    def test_explicit_gripper_offset_overrides_default(self) -> None:
        tasks: list[_FakeTask] = []
        judge = _RecordingJudge()
        default_offset = (0.01, -0.02, 0.03)
        override_offset = (0.05, 0.0, -0.01)
        pool = _make_pool(tasks, judge, default_gripper_offset=default_offset)

        def fake_observe(obs_tasks, history=None, state_history=None):
            frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in obs_tasks]
            return frames, torch.zeros((len(obs_tasks), 4), dtype=torch.float32)

        with patch.object(pool, "_observe", side_effect=fake_observe):
            pool.collect(
                _FakeActor(),
                seeds=[1, 2],
                explore=False,
                gripper_offset=override_offset,
            )

        assert len(tasks) == 2
        for task in tasks:
            assert task.gripper_offsets[-1] == override_offset
        pool.close()

    @pytest.mark.parametrize(
        ("default_offset", "explicit_offset"),
        [
            ((0.0, 0.0, 0.0), None),
            ((0.01, -0.02, 0.03), (0.0, 0.0, 0.0)),
        ],
    )
    def test_zero_gripper_offset_skips_apply_gripper_offset(
        self,
        default_offset: tuple[float, float, float],
        explicit_offset: tuple[float, float, float] | None,
    ) -> None:
        tasks: list[_FakeTask] = []
        judge = _RecordingJudge()
        pool = _make_pool(tasks, judge, default_gripper_offset=default_offset)

        def fake_observe(obs_tasks, history=None, state_history=None):
            frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in obs_tasks]
            return frames, torch.zeros((len(obs_tasks), 4), dtype=torch.float32)

        with patch.object(pool, "_observe", side_effect=fake_observe):
            pool.collect(
                _FakeActor(),
                seeds=[1, 2],
                explore=False,
                gripper_offset=explicit_offset,
            )

        assert len(tasks) == 2
        for task in tasks:
            assert task.gripper_offsets == []
        pool.close()


class TestJudgedRolloutPoolReferenceLifecycle:
    """Verify judge.set_reference_frames is set with start frames and cleared in finally."""

    def test_sets_start_frames_before_score_and_clears_after(self) -> None:
        tasks: list[_FakeTask] = []
        judge = _RecordingJudge()
        pool = _make_pool(tasks, judge, every_steps=1)

        step_counter = 0

        def fake_observe(obs_tasks, history=None, state_history=None):
            nonlocal step_counter
            val = 10 + step_counter * 50
            frames = [
                np.full((16, 16, 3), val + i, dtype=np.uint8)
                for i in range(len(obs_tasks))
            ]
            step_counter += 1
            return frames, torch.zeros((len(obs_tasks), 4), dtype=torch.float32)

        with patch.object(pool, "_observe", side_effect=fake_observe):
            pool.collect(_FakeActor(), seeds=[10, 11], explore=False)

        assert len(judge.events) >= 3
        first_kind, first_payload = judge.events[0]
        last_kind, last_payload = judge.events[-1]

        assert first_kind == "set_ref"
        assert isinstance(first_payload, list)
        assert len(first_payload) == 4
        # Episode start frames (10 and 11) are paired 1:1 with the 2 judged steps per episode.
        assert [int(frame[0, 0, 0]) for frame in first_payload] == [10, 10, 11, 11]

        assert any(kind == "score" for kind, _ in judge.events[1:-1])
        assert last_kind == "set_ref"
        assert last_payload is None
        pool.close()

    def test_clears_reference_frames_even_when_score_raises(self) -> None:
        tasks: list[_FakeTask] = []
        judge = _RecordingJudge(fail_score=RuntimeError("judge boom"))
        pool = _make_pool(tasks, judge, every_steps=1)

        def fake_observe(obs_tasks, history=None, state_history=None):
            frames = [np.full((16, 16, 3), 25 + i, dtype=np.uint8) for i in range(len(obs_tasks))]
            return frames, torch.zeros((len(obs_tasks), 4), dtype=torch.float32)

        with patch.object(pool, "_observe", side_effect=fake_observe):
            with pytest.raises(RuntimeError, match="judge boom"):
                pool.collect(_FakeActor(), seeds=[1, 2], explore=False)

        assert judge.events[0][0] == "set_ref"
        assert judge.events[0][1] is not None
        assert judge.events[-1] == ("set_ref", None)
        pool.close()
