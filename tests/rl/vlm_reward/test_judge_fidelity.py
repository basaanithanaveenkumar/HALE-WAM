"""Unit tests for JudgeFidelity reference frame lifecycle (CPU-only, mocked task/judge)."""
from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace

import numpy as np
import pytest

from Navik_VLA.rl.vlm_reward.judge_fidelity import JudgeFidelity
from Navik_VLA.rl.vlm_reward.reward_judge import RewardJudge


class _FakeRenderer:
    """Minimal renderer fake supporting close()."""

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeTask:
    """Minimal ManipulationTask fake returning distinct start frames per seed."""

    def __init__(self, max_steps: int = 4) -> None:
        self.max_steps = max_steps
        self.success_threshold = 0.05
        self.step_count = 0
        self.seed = 0
        self.data = SimpleNamespace(qpos=np.zeros(8, dtype=np.float64))
        self.camera_names = ("front",)

    def new_renderer(self) -> _FakeRenderer:
        return _FakeRenderer()

    def reset(self, seed: int | None = None) -> None:
        self.seed = int(seed or 0)
        self.step_count = 0

    def render(self, renderer=None, *args, **kwargs) -> np.ndarray:
        start_val = self.seed * 10
        pixel = min(255, start_val + self.step_count * 50)
        return np.full((16, 16, 3), pixel, dtype=np.uint8)

    def prepare_expert(self, lift=None) -> None:
        return None

    def expert_action(self, step: int = 0) -> np.ndarray:
        return np.zeros(2, dtype=np.float32)

    def step(self, action: np.ndarray) -> None:
        self.step_count += 1

    def lift(self) -> float:
        return float(self.step_count) * 0.02

    def bar_lift(self) -> float:
        return self.lift()

    def progress(self) -> float:
        return float(self.step_count) / float(self.max_steps)


class _RecordingJudge(RewardJudge):
    """Test double recording set_reference_frames and score calls in order."""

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
        return np.linspace(0.1, 0.9, num=len(frames), dtype=np.float32)


class TestJudgeFidelityReferenceLifecycle:
    """Verify JudgeFidelity pairs per-seed start frames 1:1 and clears in finally."""

    def test_measure_sets_per_seed_start_frames_and_clears_after_score(self) -> None:
        task = _FakeTask(max_steps=4)
        judge = _RecordingJudge()
        fidelity = JudgeFidelity(task=task, judge=judge)

        fidelity.measure(seeds=(1, 2), every=2)

        assert len(judge.events) == 3
        ref_kind, ref_frames = judge.events[0]
        score_kind, scored_frames = judge.events[1]
        clear_kind, clear_val = judge.events[2]

        assert ref_kind == "set_ref"
        assert score_kind == "score"
        assert clear_kind == "set_ref"
        assert clear_val is None

        assert isinstance(ref_frames, list)
        assert isinstance(scored_frames, list)
        assert len(ref_frames) == len(scored_frames)
        assert len(ref_frames) >= 2

        # Every sampled frame from seed 1 starts with value 10; seed 2 starts with value 20.
        half = len(ref_frames) // 2
        assert len(ref_frames) == 2 * half
        assert all(int(f[0, 0, 0]) == 10 for f in ref_frames[:half])
        assert all(int(f[0, 0, 0]) == 20 for f in ref_frames[half:])

    def test_measure_clears_reference_frames_when_score_raises(self) -> None:
        task = _FakeTask(max_steps=4)
        judge = _RecordingJudge(fail_score=RuntimeError("judge failed"))
        fidelity = JudgeFidelity(task=task, judge=judge)

        with pytest.raises(RuntimeError, match="judge failed"):
            fidelity.measure(seeds=(1, 2), every=2)

        assert judge.events[0][0] == "set_ref"
        assert judge.events[0][1] is not None
        assert judge.events[-1] == ("set_ref", None)
