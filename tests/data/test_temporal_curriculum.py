"""Unit tests for TemporalCurriculumConfig, TemporalCurriculum, and HorizonWindowSampler.with_dt."""

from __future__ import annotations

import random

import pytest
from pydantic import ValidationError

from Navik_VLA.core.config.sections.data.temporal_curriculum_config import (
    TemporalCurriculumConfig,
)
from Navik_VLA.core.registry import SCHEDULES
from Navik_VLA.data.datasets.horizon_sampler import HorizonWindowSampler
from Navik_VLA.data.datasets.temporal_curriculum import TemporalCurriculum


def test_temporal_curriculum_registered() -> None:
    """TemporalCurriculum is registered in SCHEDULES under 'temporal_curriculum'."""
    assert SCHEDULES.get("temporal_curriculum") is TemporalCurriculum


def test_disabled_curriculum_keeps_full_frames_and_eval_dt() -> None:
    """When enabled=False, active_frames and sample_dt stay fixed."""
    cur = TemporalCurriculum(TemporalCurriculumConfig(enabled=False, eval_dt_seconds=0.5))
    assert cur.phase_name(0, 100) == "disabled"
    assert cur.active_frames(0, 100, full_frames=6) == 6
    assert cur.sample_dt(0, 100, rng=random.Random(0)) == 0.5


def test_three_phase_horizon_and_variable_dt_schedule() -> None:
    """Phase 1 uses short frames + phase1 dt; Phase 2 unlocks all; Phase 3 locks eval dt."""
    cfg = TemporalCurriculumConfig(
        enabled=True,
        short_horizon_frames=2,
        warmup_fraction=0.3,
        cooldown_fraction=0.1,
        phase1_dt_choices=[0.25, 0.4],
        phase2_dt_choices=[0.5, 0.75],
        eval_dt_seconds=0.5,
    )
    cur = TemporalCurriculum(cfg)
    rng = random.Random(42)

    assert cur.phase_name(10, 100) == "warmup_short"
    assert cur.active_frames(10, 100, full_frames=6) == 2
    assert cur.sample_dt(10, 100, rng=rng) in cfg.phase1_dt_choices

    assert cur.phase_name(50, 100) == "full_variable_dt"
    assert cur.active_frames(50, 100, full_frames=6) == 6
    assert cur.sample_dt(50, 100, rng=rng) in cfg.phase2_dt_choices

    assert cur.phase_name(95, 100) == "cooldown_eval_dt"
    assert cur.active_frames(95, 100, full_frames=6) == 6
    assert cur.sample_dt(95, 100, rng=rng) == 0.5


def test_horizon_sampler_with_dt() -> None:
    """with_dt returns a new sampler scaled to dt_seconds * frames."""
    base = HorizonWindowSampler(fps=10.0, prediction_horizon_seconds=3.0, num_predict_frames=6)
    short = base.with_dt(0.25, num_predict_frames=2)
    assert short.prediction_horizon_seconds == pytest.approx(0.5)
    assert short.num_predict_frames == 2
    assert base.prediction_horizon_seconds == pytest.approx(3.0)


def test_invalid_temporal_curriculum_config_raises() -> None:
    """warmup + cooldown >= 1.0 or non-positive dt raises ValidationError."""
    with pytest.raises(ValidationError):
        TemporalCurriculumConfig(warmup_fraction=0.7, cooldown_fraction=0.3)
    with pytest.raises(ValidationError):
        TemporalCurriculumConfig(phase1_dt_choices=[0.0, 0.5])


def test_progress_based_schedule_and_select_future_indices() -> None:
    """1-epoch step progress transitions across all 3 phases and selects valid frame indices."""
    cfg = TemporalCurriculumConfig(
        enabled=True,
        short_horizon_frames=2,
        warmup_fraction=0.3,
        cooldown_fraction=0.1,
        phase1_dt_choices=[0.5],
        phase2_dt_choices=[0.5, 1.0],
        eval_dt_seconds=0.5,
    )
    cur = TemporalCurriculum(cfg)
    assert cur.phase_name_for_progress(0.0) == "warmup_short"
    assert cur.select_future_indices(0.1, full_frames=6, rng=random.Random(0)) == [0, 1]

    assert cur.phase_name_for_progress(0.5) == "full_variable_dt"
    idx_p2 = cur.select_future_indices(0.5, full_frames=6, rng=random.Random(1))
    assert idx_p2 and all(0 <= i < 6 for i in idx_p2)
    assert idx_p2 == sorted(set(idx_p2))

    assert cur.phase_name_for_progress(0.95) == "cooldown_eval_dt"
    assert cur.select_future_indices(0.95, full_frames=6, rng=random.Random(0)) == [0, 1, 2, 3, 4, 5]
