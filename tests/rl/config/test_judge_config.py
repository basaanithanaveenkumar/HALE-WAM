"""Unit tests for ``Navik_VLA.rl.config.judge_config.JudgeConfig``."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from Navik_VLA.rl.config.judge_config import JudgeConfig


def test_judge_config_defaults() -> None:
    """Default field values match the documented reward-judge schema."""
    cfg = JudgeConfig()
    assert cfg.name == "vlm_rating"
    assert cfg.model_id == "smolvlm2_256m"
    assert cfg.every_steps == 5
    assert cfg.batch_size == 8
    assert cfg.image_size == 224
    assert cfg.baseline_score == 0.0
    assert cfg.progress_weight == 0.0
    assert cfg.api_key_env == "GEMINI_API_KEY"
    assert cfg.max_concurrency == 4
    assert cfg.timeout_s == 30.0
    assert cfg.max_retries == 4
    assert cfg.use_start_reference is True


def test_judge_config_question_formats_instruction() -> None:
    """Default judge prompt formats ``{instruction}`` cleanly."""
    cfg = JudgeConfig()
    formatted = cfg.question.format(instruction="test task")
    assert "test task" in formatted


@pytest.mark.parametrize("bad_steps", [0, -1])
def test_judge_config_rejects_non_positive_every_steps(bad_steps: int) -> None:
    """``every_steps`` must be strictly positive."""
    with pytest.raises(ValidationError):
        JudgeConfig(every_steps=bad_steps)


@pytest.mark.parametrize("bad_score", [-0.1, 2.0])
def test_judge_config_rejects_out_of_range_baseline_score(bad_score: float) -> None:
    """``baseline_score`` must lie within ``[0.0, 1.0]``."""
    with pytest.raises(ValidationError):
        JudgeConfig(baseline_score=bad_score)


def test_judge_config_accepts_boundary_values() -> None:
    """Valid boundary values are accepted."""
    cfg = JudgeConfig(every_steps=1, baseline_score=1.0, max_retries=1, progress_weight=0.0)
    assert cfg.every_steps == 1
    assert cfg.baseline_score == 1.0
    assert cfg.max_retries == 1


def test_judge_config_rejects_unknown_field() -> None:
    """``StrictModel`` forbids undeclared configuration keys."""
    with pytest.raises(ValidationError):
        JudgeConfig(unknown_option=True)  # type: ignore[call-arg]
