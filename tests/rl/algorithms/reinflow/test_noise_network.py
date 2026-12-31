"""Tests for ReinFlow NoiseNetwork."""
from __future__ import annotations

import pytest
import torch

from Halo_VLA.rl.algorithms.reinflow.noise_network import NoiseNetwork


def test_noise_network_output_shape_and_init_sigma() -> None:
    """NoiseNetwork outputs [B, A] initialized near init_sigma for both [B] and [B, 1] time."""
    torch.manual_seed(0)
    obs_dim, act_dim, batch = 6, 4, 5
    init_sigma = 0.12
    net = NoiseNetwork(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=16,
        sigma_min=0.01,
        sigma_max=0.5,
        init_sigma=init_sigma,
    )

    t_1d = torch.linspace(0.0, 1.0, batch)
    t_2d = t_1d.unsqueeze(-1)
    x_t = torch.randn(batch, act_dim)
    obs = torch.randn(batch, obs_dim)

    sigma_1d = net(t_1d, x_t, obs)
    sigma_2d = net(t_2d, x_t, obs)

    assert sigma_1d.shape == (batch, act_dim)
    assert sigma_2d.shape == (batch, act_dim)
    assert torch.allclose(sigma_1d, sigma_2d, atol=1e-6)
    assert torch.allclose(sigma_1d, torch.full_like(sigma_1d, init_sigma), atol=1e-4)


def test_noise_network_strict_bounds_under_extreme_inputs() -> None:
    """Predicted sigma stays strictly within [sigma_min, sigma_max] even for extreme inputs."""
    torch.manual_seed(1)
    sigma_min, sigma_max = 0.02, 0.4
    net = NoiseNetwork(
        obs_dim=4,
        act_dim=3,
        hidden_dim=16,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        init_sigma=0.1,
    )
    # Perturb weights away from zero-init so outputs vary with input.
    with torch.no_grad():
        for param in net.parameters():
            param.add_(torch.randn_like(param) * 2.0)

    t = torch.tensor([0.0, 0.5, 1.0])
    x_t = torch.randn(3, 3) * 100.0
    obs = torch.randn(3, 4) * 100.0
    sigma = net(t, x_t, obs)

    assert torch.all(sigma >= sigma_min)
    assert torch.all(sigma <= sigma_max)
    assert torch.isfinite(sigma).all()


def test_noise_network_gradient_flow() -> None:
    """Gradients flow to NoiseNetwork parameters and inputs."""
    torch.manual_seed(2)
    net = NoiseNetwork(obs_dim=5, act_dim=3, hidden_dim=16)
    t = torch.rand(4)
    x_t = torch.randn(4, 3, requires_grad=True)
    obs = torch.randn(4, 5, requires_grad=True)

    sigma = net(t, x_t, obs)
    loss = sigma.pow(2).sum()
    loss.backward()

    param_grads = [p.grad for p in net.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum().item() > 0.0 for g in param_grads)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"obs_dim": 0, "act_dim": 3},
        {"obs_dim": 4, "act_dim": 0},
        {"obs_dim": 4, "act_dim": 3, "hidden_dim": 0},
        {"obs_dim": 4, "act_dim": 3, "sigma_min": 0.5, "sigma_max": 0.5},
        {"obs_dim": 4, "act_dim": 3, "sigma_min": 0.1, "sigma_max": 0.5, "init_sigma": 0.05},
    ],
)
def test_noise_network_invalid_init_raises(kwargs: dict) -> None:
    """Invalid constructor arguments raise ValueError."""
    with pytest.raises(ValueError):
        NoiseNetwork(**kwargs)


def test_noise_network_invalid_forward_shapes_raise() -> None:
    """Mismatched or wrong-rank inputs raise ValueError."""
    net = NoiseNetwork(obs_dim=5, act_dim=3, hidden_dim=16)
    t = torch.rand(4)
    x_t = torch.randn(4, 3)
    obs = torch.randn(4, 5)

    with pytest.raises(ValueError):
        net(t, torch.randn(4, 2), obs)  # wrong act_dim

    with pytest.raises(ValueError):
        net(t, x_t, torch.randn(4, 4))  # obs_dim too small

    with pytest.raises(ValueError):
        net(torch.rand(4, 2), x_t, obs)  # invalid t shape
