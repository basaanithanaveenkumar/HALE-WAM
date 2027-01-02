"""Shapes and information flow of the VITA building blocks."""

import pytest
import torch

from Navik_VLA.core.exceptions import NavikVLAConfigError, ModelInputError
from Navik_VLA.nn.blocks.vita import (
    ActionEncoder,
    QKNormAttention,
    SourceQFormer,
    TemporalActionDecoder,
    VelocityNetwork,
)


def qformer():
    torch.manual_seed(0)
    return SourceQFormer(
        video_dim=16,
        text_dim=12,
        proprio_dim=3,
        latent_dim=8,
        width=32,
        num_queries=4,
        num_layers=2,
        num_heads=4,
        ffn_dim=64,
    ).eval()


def observation(batch=2, patches=6, words=3):
    torch.manual_seed(1)
    return (
        torch.randn(batch, patches, 16),
        torch.randn(batch, patches, 16),
        torch.randn(batch, words, 12),
        torch.ones(batch, words, dtype=torch.bool),
        torch.randn(batch, 3),
    )


def test_masked_memory_slots_are_ignored():
    attention = QKNormAttention(16, 4, 4)
    query, memory = torch.randn(1, 2, 16), torch.randn(1, 3, 16)
    changed = memory.clone()
    changed[:, 2] += 7.0
    mask = torch.tensor([[True, True, False]])
    torch.testing.assert_close(
        attention(query, memory, mask=mask), attention(query, changed, mask=mask)
    )


@pytest.mark.parametrize("which", [0, 1, 2, 4])
def test_source_latent_depends_on_keys_values_words_and_state(which):
    model, inputs = qformer(), list(observation())
    before = model(*inputs)
    inputs[which] = inputs[which] + torch.randn_like(inputs[which])
    assert before.shape == (2, 8) and not torch.allclose(before, model(*inputs))


def test_padded_words_do_not_reach_the_source_latent():
    model, inputs = qformer(), list(observation())
    inputs[3][:, -1] = False
    before = model(*inputs)
    inputs[2] = inputs[2].clone()
    inputs[2][:, -1] += 100.0
    torch.testing.assert_close(before, model(*inputs))


def test_source_latent_of_a_sample_does_not_depend_on_the_batch():
    model, inputs = qformer(), observation(batch=3)
    torch.testing.assert_close(model(*inputs)[1:2], model(*(x[1:2] for x in inputs)))


def test_padded_actions_do_not_change_the_action_latent():
    encoder = ActionEncoder(horizon=32, action_dim=7, latent_dim=8, hidden_dim=16)
    actions = torch.randn(2, 32, 7)
    padding = torch.zeros(2, 32, dtype=torch.bool)
    padding[:, 20:] = True
    changed = actions.clone()
    changed[:, 20:] += 5.0
    torch.testing.assert_close(encoder(actions, padding), encoder(changed, padding))
    assert encoder(actions).shape == (2, 8)


def test_action_encoder_rejects_another_chunk_shape():
    with pytest.raises(ModelInputError):
        ActionEncoder(horizon=32, action_dim=7, latent_dim=8, hidden_dim=16)(torch.randn(2, 16, 7))


def test_released_decoder_shape_and_wrong_channel_list():
    assert TemporalActionDecoder(32, 7, 512)(torch.randn(2, 512)).shape == (2, 32, 7)
    with pytest.raises(NavikVLAConfigError):
        TemporalActionDecoder(32, 7, 8, channels=(16, 16))


def test_velocity_depends_on_latent_and_time():
    torch.manual_seed(0)
    net = VelocityNetwork(
        8, width=32, num_layers=2, num_heads=4, head_dim=8, ffn_dim=64, frequency_dim=16
    ).eval()
    latent = torch.randn(3, 8)
    early, late = net(latent, torch.full((3,), 1000.0)), net(latent, torch.full((3,), 250.0))
    assert early.shape == (3, 8) and not torch.allclose(early, late)
    assert not torch.allclose(early, net(latent + 1.0, torch.full((3,), 1000.0)))


def test_the_released_state_normalisation_hides_a_constant_offset():
    """Upstream behaviour: only the video memory can carry the state's mean and scale."""
    model, inputs = qformer(), list(observation())
    before = model(*inputs)
    inputs[4] = inputs[4] * 2.0 + 0.7
    torch.testing.assert_close(before, model(*inputs), atol=1e-3, rtol=1e-3)
