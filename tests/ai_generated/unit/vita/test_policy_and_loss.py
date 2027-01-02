"""The policy's run-time path, the three losses and the toy task."""

import pytest
import torch

from Navik_VLA.core.config.sections.vita import VitaToyConfig
from Navik_VLA.data.datasets.toy_dots import DotReachTask
from Navik_VLA.core.exceptions import NavikVLAConfigError, ModelInputError
from Navik_VLA.nn.models.vita import VitaLoss, VitaPolicyBuilder


@pytest.fixture(name="policy")
def fixture_policy():
    torch.manual_seed(0)
    return VitaPolicyBuilder(VitaToyConfig()).build()


def test_toy_actions_run_from_the_state_to_the_named_dot():
    torch.manual_seed(0)
    task = DotReachTask(image_size=64)
    batch = task.batch(64)
    torch.testing.assert_close(batch["actions"][:, 0], batch["state"])
    channel = batch["instruction"] * 2  # red is channel 0, blue channel 2
    blob = batch["image"][torch.arange(64), channel]
    grid = torch.linspace(-1, 1, 64)
    centre = (
        torch.stack([(blob.sum(1) * grid).sum(1), (blob.sum(2) * grid).sum(1)], dim=1)
        / blob.sum((1, 2))[:, None]
    )
    assert (centre - batch["actions"][:, -1]).abs().mean() < 0.03


def test_the_start_position_reaches_the_actions(policy):
    """Regression: with the state only in the Q-Former, two positions could look identical."""
    batch = DotReachTask().batch(1)
    here = policy.predict(batch["image"], batch["instruction"], torch.tensor([[0.1, 0.5]]))
    there = policy.predict(batch["image"], batch["instruction"], torch.tensor([[-0.7, -0.3]]))
    assert (here - there).abs().max() > 1e-2


def test_prediction_never_uses_the_action_encoder(policy):
    calls = []
    policy.action_encoder.register_forward_hook(lambda *_: calls.append(1))
    batch = DotReachTask().batch(3)
    assert policy.predict(batch["image"], batch["instruction"], batch["state"], 1).shape == (
        3,
        32,
        2,
    )
    assert not calls


def test_every_parameter_is_trained(policy):
    total, _ = VitaLoss()(policy, DotReachTask().batch(4))
    total.backward()
    assert [name for name, p in policy.named_parameters() if p.grad is None] == []


def test_fla_alone_trains_the_run_time_path_but_not_the_action_encoder(policy):
    total, _ = VitaLoss(fm_weight=0.0, ae_weight=0.0, fla_weight=1.0)(
        policy, DotReachTask().batch(4)
    )
    total.backward()
    assert policy.source.output_projection.weight.grad.abs().sum() > 0
    assert policy.velocity.head.weight.grad.abs().sum() > 0
    assert all(
        p.grad is None or p.grad.abs().sum() == 0 for p in policy.action_encoder.parameters()
    )


def test_total_is_the_weighted_sum(policy):
    batch = DotReachTask().batch(4)
    torch.manual_seed(1)
    total, parts = VitaLoss(1.0, 0.5, 0.25)(policy, batch)
    assert total.item() == pytest.approx(
        parts["fm"] + 0.5 * parts["ae"] + 0.25 * parts["fla"], rel=1e-5
    )


def test_padded_steps_are_left_out_of_the_action_error():
    predicted, actions = torch.zeros(1, 4, 2), torch.zeros(1, 4, 2)
    actions[:, 3] = 100.0
    padding = torch.tensor([[False, False, False, True]])
    assert VitaLoss.action_l1(predicted, actions, padding).item() == 0.0
    with pytest.raises(ModelInputError):
        VitaLoss.action_l1(predicted, actions, torch.ones(1, 4, dtype=torch.bool))


def test_invalid_loss_settings_are_rejected():
    with pytest.raises(NavikVLAConfigError):
        VitaLoss(fla_weight=-1.0)
    with pytest.raises(NavikVLAConfigError):
        VitaLoss(rollout_steps=0)
