"""Unit tests for JudgeBuilder and JudgeConfig defaults/validation."""
from __future__ import annotations

from unittest.mock import patch

import pytest
from pydantic import ValidationError

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.rl.config.judge_config import JudgeConfig
from Navik_VLA.rl.vlm_reward import REWARD_JUDGES
from Navik_VLA.rl.vlm_reward.gemini_reward_judge import (
    DEFAULT_MODEL,
    GeminiRewardJudge,
)
from Navik_VLA.rl.vlm_reward.judge_builder import JudgeBuilder


class TestJudgeConfigDefaults:
    """Verify backward-compatible defaults and Gemini schema constraints."""

    def test_backward_compatible_defaults(self) -> None:
        cfg = JudgeConfig()
        assert cfg.name == "vlm_rating"
        assert cfg.model_id == "smolvlm2_256m"
        assert cfg.api_key_env == "GEMINI_API_KEY"
        assert cfg.max_concurrency == 4
        assert cfg.timeout_s == pytest.approx(30.0)
        assert cfg.max_retries == 4
        assert cfg.use_start_reference is True

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"every_steps": 0},
            {"batch_size": 0},
            {"image_size": 0},
            {"baseline_score": -0.1},
            {"baseline_score": 1.1},
            {"progress_weight": -0.01},
            {"max_concurrency": 0},
            {"timeout_s": 0.0},
            {"max_retries": 0},
        ],
    )
    def test_invalid_config_fields_raise_validation_error(self, kwargs: dict) -> None:
        with pytest.raises(ValidationError):
            JudgeConfig(**kwargs)


class TestJudgeBuilder:
    """Verify JudgeBuilder dispatches registered judges without unnecessary VLM loads."""

    def test_build_gemini_rating_without_loading_vlm_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
        cfg = JudgeConfig(
            name="gemini_rating",
            model_id="gemini-2.5-flash",
            image_size=256,
            max_concurrency=2,
            timeout_s=15.0,
            max_retries=2,
            use_start_reference=True,
        )
        captured: dict = {}
        orig_init = GeminiRewardJudge.__init__

        def spy_init(self, *args, **kwargs):
            captured.update(kwargs)
            return orig_init(self, *args, **kwargs)

        with (
            patch(
                "Navik_VLA.rl.vlm_reward.judge_builder.VlmModel",
                side_effect=AssertionError("VlmModel must not be loaded for gemini_rating"),
            ),
            patch.object(GeminiRewardJudge, "__init__", spy_init),
        ):
            judge = JudgeBuilder().build(cfg, instruction="lift the bar", device="cpu")

        assert isinstance(judge, GeminiRewardJudge)
        assert "lift the bar" in captured["question"]
        assert "{instruction}" not in captured["question"]
        assert captured["model_id"] == "gemini-2.5-flash"
        assert captured["image_size"] == 256
        assert captured["max_concurrency"] == 2
        assert captured["timeout_s"] == pytest.approx(15.0)
        assert captured["max_retries"] == 2
        assert captured["use_start_reference"] is True

    def test_build_gemini_rating_uses_default_model_when_omitted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
        cfg = JudgeConfig(name="gemini_rating")
        captured: dict = {}
        orig_init = GeminiRewardJudge.__init__

        def spy_init(self, *args, **kwargs):
            captured.update(kwargs)
            return orig_init(self, *args, **kwargs)

        with (
            patch(
                "Navik_VLA.rl.vlm_reward.judge_builder.VlmModel",
                side_effect=AssertionError("VlmModel must not be loaded for gemini_rating"),
            ),
            patch.object(GeminiRewardJudge, "__init__", spy_init),
        ):
            judge = JudgeBuilder().build(cfg, instruction="lift the bar", device="cpu")

        assert isinstance(judge, GeminiRewardJudge)
        assert captured["model_id"] == DEFAULT_MODEL

    def test_build_gemini_rating_rejects_local_vlm_alias(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
        cfg = JudgeConfig(name="gemini_rating", model_id="smolvlm2_256m")
        with pytest.raises(NavikVLAConfigError):
            JudgeBuilder().build(cfg, instruction="lift the bar", device="cpu")

    def test_build_gemini_rating_missing_key_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        cfg = JudgeConfig(name="gemini_rating", model_id="gemini-2.5-flash")
        with patch(
            "Navik_VLA.rl.vlm_reward.judge_builder.VlmModel",
            side_effect=AssertionError("VlmModel must not be loaded for gemini_rating"),
        ):
            with pytest.raises(NavikVLAConfigError, match=r"export GEMINI_API_KEY="):
                JudgeBuilder().build(cfg, instruction="lift the bar", device="cpu")

    def test_build_sim_height_without_loading_vlm_model(self) -> None:
        cfg = JudgeConfig(name="sim_height")
        with patch(
            "Navik_VLA.rl.vlm_reward.judge_builder.VlmModel",
            side_effect=AssertionError("VlmModel must not be loaded for sim_height"),
        ):
            judge = JudgeBuilder().build(cfg, instruction="lift the bar", device="cpu")

        sim_height_cls = REWARD_JUDGES.get("sim_height")
        assert isinstance(judge, sim_height_cls)
        assert type(judge).__name__ == "SimHeightJudge"

    def test_build_unknown_judge_raises_config_error(self) -> None:
        cfg = JudgeConfig(name="nonexistent_judge_name")
        with pytest.raises(NavikVLAConfigError):
            JudgeBuilder().build(cfg, instruction="lift the bar", device="cpu")
