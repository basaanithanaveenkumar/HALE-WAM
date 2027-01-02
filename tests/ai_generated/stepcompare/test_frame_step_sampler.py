"""Both samplers on the flow z' = -z, whose exact solution and average velocity are known."""

import math

import pytest
import torch

from Navik_VLA.visualization.stepcompare.frame_step_sampler import FrameStepSampler


def instantaneous(z, r, t):
    """Velocity of the flow at the point: ``-z`` (r = t)."""
    return -z


def exact_average(z, r, t):
    """Exact average velocity of z' = -z over [r, t] for a point z at time r."""
    length = (t - r).view(-1, 1)
    return z * ((-length).exp() - 1) / length.clamp(min=1e-8)


def velocity(z, r, t):
    # one network answers both questions, as the checkpoint does: r = t is the instant velocity
    return torch.where((t - r).view(-1, 1) < 1e-8, instantaneous(z, r, t), exact_average(z, r, t))


NOISE = torch.tensor([[1.0, -2.0], [0.5, 3.0]])
EXACT = NOISE * math.exp(-1.0)


@pytest.mark.parametrize("steps", [1, 2, 4, 8])
def test_mean_flow_is_exact_at_every_step_count(steps):
    out = FrameStepSampler.mean_flow(velocity, NOISE, steps)
    torch.testing.assert_close(out, EXACT, atol=1e-5, rtol=1e-5)


def test_flow_matching_needs_steps_to_converge():
    errors = [(FrameStepSampler.flow_matching(velocity, NOISE, n) - EXACT).abs().max().item() for n in (1, 2, 4, 8, 16)]
    assert errors[0] > 0.3                         # one Euler step lands at 0 instead of 0.37
    assert errors == sorted(errors, reverse=True)  # more steps, smaller error
    assert errors[-1] < errors[0] / 8


def test_flow_matching_asks_for_the_instant_velocity():
    seen = []

    def spy(z, r, t):
        seen.append(((t - r).abs().max().item(), r[0].item()))
        return -z

    FrameStepSampler.flow_matching(spy, NOISE, 4)
    assert [gap for gap, _ in seen] == [0.0] * 4
    assert [start for _, start in seen] == pytest.approx([0.0, 0.25, 0.5, 0.75])


def test_mean_flow_asks_for_the_interval_velocity():
    seen = []

    def spy(z, r, t):
        seen.append((r[0].item(), t[0].item()))
        return -z

    FrameStepSampler.mean_flow(spy, NOISE, 2)
    assert seen == pytest.approx([(0.0, 0.5), (0.5, 1.0)])
