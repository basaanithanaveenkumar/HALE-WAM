"""The study code, end to end, on a flow with a known answer (z' = -z) instead of a network."""

import numpy as np
import pytest
import torch

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.visualization.stepstudy.step_study_runner import StepStudyRunner
from Navik_VLA.visualization.stepstudy.study_arm import StudyArm
from Navik_VLA.visualization.stepstudy.study_result import StudyResult


def velocity(z, r, t):
    """One network for both questions: the exact instant velocity when r = t, the exact average otherwise."""
    length = (t - r).view(-1, 1, 1, 1)
    average = z * ((-length).exp() - 1) / length.clamp(min=1e-8)
    return torch.where(length < 1e-8, -z, average)


def batch(moments=2):
    return [{"future_frames": torch.randn(1, 3, 3, 8, 8)} for _ in range(moments)]


def arms():
    return [StudyArm("flow matching", "flow_matching", lambda b: velocity),
            StudyArm("MeanFlow", "mean_flow", lambda b: velocity)]


@pytest.fixture(scope="module")
def result():
    return StepStudyRunner(arms(), (1, 2, 4, 8), seeds=2, reference_steps=64, device=torch.device("cpu")).run(batch())


def test_shapes(result):
    assert result.truth_db.shape == result.self_db.shape == (2, 4, 2, 3, 2)


def test_mean_flow_is_converged_at_one_step_flow_matching_is_not(result):
    own = result.mean("self")
    assert own[1].min() > own[1].max() - 3.0  # MeanFlow is the same at every step count
    assert own[0][0] < own[1][0] - 3.0        # one Euler step is far from the converged sample
    assert list(own[0]) == sorted(own[0])     # and flow matching improves with every doubling
    assert result.steps_within("self", 1) == 1
    assert result.steps_within("self", 0) > 1


def test_save_and_load(result, tmp_path):
    result.save(tmp_path / "study.json")
    loaded = StudyResult.load(tmp_path / "study.json")
    assert loaded.labels == result.labels and loaded.steps == result.steps
    np.testing.assert_allclose(loaded.self_db, result.self_db)


def test_rejects_steps_that_reach_the_reference():
    with pytest.raises(NavikVLAConfigError):
        StepStudyRunner(arms(), (1, 64), seeds=1, reference_steps=64, device=torch.device("cpu"))


def test_unknown_metric(result):
    with pytest.raises(ValueError):
        result.mean("lpips")
