"""Judges turn a model's answer probabilities, or the true height, into a reward."""

import numpy as np
import pytest

from Halo_VLA.exceptions import HaloVLAConfigError
from Halo_VLA.rl.vlm_ppo.config.judge_config import JudgeConfig
from Halo_VLA.rl.vlm_ppo.judge_fidelity import JudgeFidelity
from Halo_VLA.rl.vlm_ppo.reward import REWARD_JUDGES, SimHeightJudge, VlmRatingJudge, VlmYesNoJudge
from Halo_VLA.rl.vlm_ppo.reward.judge_builder import JudgeBuilder

DARK = np.zeros((4, 4, 3), np.uint8)
BRIGHT = np.full((4, 4, 3), 255, np.uint8)


def test_rating_is_the_expected_digit_over_nine(fake_vlm):
    scores = VlmRatingJudge(fake_vlm, "how high?").score([DARK, BRIGHT], [0, 0])
    np.testing.assert_allclose(scores, [0.0, 1.0])


def test_yes_no_is_the_probability_of_yes(fake_vlm):
    scores = VlmYesNoJudge(fake_vlm, "lifted?").score([DARK, BRIGHT], [0, 0])
    np.testing.assert_allclose(scores, [1.0, 0.0])  # the fake's first answer is "Yes"


def test_a_vision_judge_ignores_the_true_height(fake_vlm):
    judge = VlmRatingJudge(fake_vlm, "how high?")
    np.testing.assert_array_equal(judge.score([DARK], [0.0]), judge.score([DARK], [9.0]))


def test_sim_height_is_clipped():
    np.testing.assert_allclose(SimHeightJudge(0.1).score([DARK] * 3, [-1, 0.05, 1]), [0, 0.5, 1])


def test_registry_and_builder():
    assert {"vlm_rating", "vlm_yes_no", "sim_height"} <= set(REWARD_JUDGES.keys())
    judge = JudgeBuilder().build(JudgeConfig(name="sim_height"), "lift", "cpu")
    assert isinstance(judge, SimHeightJudge)
    with pytest.raises(HaloVLAConfigError, match="unknown reward judge"):
        JudgeBuilder().build(JudgeConfig(name="nope"), "lift", "cpu")


def test_vlm_model_aliases_resolve_to_hub_ids():
    from Halo_VLA.rl.vlm_ppo.reward.vlm_models import VLM_MODELS, resolve_model_id

    assert resolve_model_id("lfm3_vl_2b") == "LiquidAI/LFM3-VL-2B"
    # A full Hub id passes through, so a new model needs no code change.
    assert resolve_model_id("some/new-model") == "some/new-model"
    # The default judge model is a registered alias, not a hard-coded id.
    assert JudgeConfig().model_id in VLM_MODELS


def test_fidelity_numbers():
    lifts = np.array([0.0, 0.01, 0.08, 0.1])
    assert JudgeFidelity._spearman(np.array([1, 2, 3, 4]), lifts) == pytest.approx(1.0)
    assert JudgeFidelity._auc(np.array([1, 2, 3, 4]), lifts > 0.05) == 1.0
    assert JudgeFidelity._auc(np.ones(4), lifts > 0.05) == 0.5
    assert np.isnan(JudgeFidelity._spearman(np.ones(4), lifts))
