"""Direction, weighting and sampler of the flow between z0 and z1."""

import pytest
import torch

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.nn.blocks.vita import LatentFlow


@pytest.mark.parametrize("steps", [1, 2, 10])
def test_true_velocity_reaches_the_target_in_any_number_of_steps(steps):
    source, target = torch.randn(5, 8), torch.randn(5, 8)
    flow = LatentFlow()
    endpoint = flow.rollout(lambda z, t: source - target, source, steps)
    torch.testing.assert_close(endpoint, target)


def test_interpolation_runs_from_target_at_sigma_0_to_source_at_sigma_1():
    source, target = torch.randn(2, 4), torch.randn(2, 4)
    point, velocity = LatentFlow.interpolate(source, target, torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(point[0], target[0])
    torch.testing.assert_close(point[1], source[1])
    torch.testing.assert_close(velocity, source - target)


def test_training_weight_averages_one_and_peaks_in_the_middle():
    weight = LatentFlow().training_weight(torch.linspace(1.0, 0.0, 1001)[:-1])
    assert weight.mean().item() == pytest.approx(1.0, abs=1e-4)
    middle = LatentFlow().training_weight(torch.tensor([0.5, 0.05, 0.95]))
    assert middle[0] > middle[1] and middle[0] > middle[2]


def test_network_sees_timesteps_from_1000_downwards():
    seen = []
    LatentFlow().rollout(lambda z, t: seen.append(float(t[0])) or z * 0, torch.zeros(1, 2), 4)
    assert seen == [1000.0, 750.0, 500.0, 250.0]


def test_gradients_reach_the_source_through_every_step():
    source = torch.randn(3, 4, requires_grad=True)
    net = torch.nn.Linear(4, 4)
    LatentFlow().rollout(lambda z, t: net(z), source, 3).sum().backward()
    assert source.grad.abs().sum() > 0 and net.weight.grad.abs().sum() > 0


def test_a_rollout_needs_a_step():
    with pytest.raises(NavikVLAConfigError):
        LatentFlow().rollout(lambda z, t: z, torch.zeros(1, 2), 0)


def test_flow_matching_has_no_weight_at_the_start_time():
    """As released: at sigma 1, where a 1-step sampler asks, only FLA shapes the network."""
    assert LatentFlow().training_weight(torch.tensor([1.0])).item() == pytest.approx(0.0, abs=1e-6)
