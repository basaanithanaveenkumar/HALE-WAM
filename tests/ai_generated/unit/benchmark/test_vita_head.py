"""The VITA head on cached features: units, inputs and training."""

from pathlib import Path

import pytest
import torch
from hale_core.config.load import load_yaml_tree, validate_config

from Navik_VLA.evaluation.benchmark import EpisodeFeatures
from Navik_VLA.core.config.sections.benchmark import DroidCompareConfig
from Navik_VLA.core.config.sections.vita import VitaModelConfig, VitaTrainConfig
from Navik_VLA.nn.models.vita.feature_vita_builder import FeatureVitaBuilder
from Navik_VLA.training.vita_head_trainer import VitaHeadTrainer

SIZE = VitaModelConfig(
    latent_dim=16,
    source_width=32,
    num_queries=4,
    source_layers=1,
    source_ffn_dim=32,
    encoder_hidden_dim=16,
    decoder_channels=[16, 16, 16, 16],
    velocity_width=32,
    velocity_layers=1,
    velocity_ffn_dim=32,
    velocity_head_dim=8,
    frequency_dim=16,
)


@pytest.fixture(name="features")
def fixture_features():
    torch.manual_seed(0)
    mask = torch.ones(8, 16, dtype=torch.bool)
    mask[:, 12:] = False
    actions = torch.rand(8, 16, 7) * 4 + 10  # far from [-1, 1] on purpose
    actions[~mask] = 0.0
    return EpisodeFeatures(
        memory=torch.randn(8, 5, 24),
        words=torch.randn(8, 3, 24),
        word_mask=torch.ones(8, 3, dtype=torch.bool),
        state=torch.randn(8, 7),
        action_hiddens=torch.randn(8, 1, 24),
        actions=actions,
        action_mask=mask,
    )


def test_actions_are_scaled_from_the_real_steps_only(features):
    policy = FeatureVitaBuilder(SIZE).build(features)
    scaled = policy.normalise(features.actions)[features.action_mask]
    torch.testing.assert_close(scaled.min(0).values, -torch.ones(7))
    torch.testing.assert_close(scaled.max(0).values, torch.ones(7))


def test_predictions_come_back_in_dataset_units(features):
    policy = FeatureVitaBuilder(SIZE).build(features)
    VitaHeadTrainer(policy, features, VitaTrainConfig(steps=60, batch_size=8)).train()
    chunks = policy.predict_actions(features.select(torch.arange(8)))
    assert chunks.shape == (8, 16, 7)
    assert (
        chunks[features.action_mask] - features.actions[features.action_mask]
    ).abs().mean() < 2.0


def test_the_comparison_config_loads():
    path = Path(__file__).resolve().parents[4] / "configs" / "droid_compare.yaml"
    config = validate_config(load_yaml_tree(path), DroidCompareConfig)
    assert [run.name for run in config.runs] == ["without_mot", "with_mot"]
    assert 2 * 2 ** (len(config.vita_model.decoder_channels) - 1) == 16
