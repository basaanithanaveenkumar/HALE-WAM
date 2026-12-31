"""Tests for RTCPolicy registration, stateful prefix tracking, and boundary_jerk."""

from __future__ import annotations

import torch
from torch import nn

from Halo_VLA.rl.algorithms.rtc.rtc_config import RTCConfig
from Halo_VLA.rl.algorithms.rtc.rtc_policy import RTCPolicy
from Halo_VLA.rl.registry import ALGORITHMS


class _TinyChunkActor(nn.Module):
    """Minimal chunk velocity actor returning [B, H, A]."""

    def __init__(self, act_dim: int = 4, obs_dim: int = 6) -> None:
        super().__init__()
        self.act_dim = act_dim
        self.net = nn.Sequential(
            nn.Linear(act_dim + obs_dim + 1, 16),
            nn.Tanh(),
            nn.Linear(16, act_dim),
        )

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        bsz, horizon, _ = x_t.shape
        obs_exp = obs.unsqueeze(1).expand(bsz, horizon, -1)
        t_exp = t.reshape(bsz, 1, 1).expand(bsz, horizon, 1).to(dtype=x_t.dtype, device=x_t.device)
        return self.net(torch.cat([x_t, obs_exp, t_exp], dim=-1))


def test_rtc_registered_in_algorithms() -> None:
    """RTCPolicy is registered under 'rtc' in ALGORITHMS."""
    assert "rtc" in ALGORITHMS
    assert ALGORITHMS.get("rtc") is RTCPolicy


def test_rtc_policy_stateful_prefix_tracking_and_reset() -> None:
    """plan_chunk tracks committed prefix across calls and reset_prefix clears it."""
    torch.manual_seed(0)
    bsz, horizon, act_dim, obs_dim, delay = 2, 8, 4, 6, 3
    actor = _TinyChunkActor(act_dim=act_dim, obs_dim=obs_dim)
    cfg = RTCConfig(chunk_size=horizon, min_prefix_steps=1, max_prefix_steps=4, num_flow_steps=4, mode="training_time")
    policy = RTCPolicy(actor=actor, config=cfg, action_dim=act_dim)

    obs = torch.randn(bsz, obs_dim)
    noise = torch.randn(bsz, horizon, act_dim)

    with torch.no_grad():
        chunk_1 = policy.plan_chunk(obs, delay_steps=delay, noise=noise.clone())
        assert chunk_1.shape == (bsz, horizon, act_dim)

        chunk_2 = policy.plan_chunk(obs, delay_steps=delay, noise=noise.clone())
        assert chunk_2.shape == (bsz, horizon, act_dim)

        policy.reset_prefix()
        chunk_after_reset = policy.plan_chunk(obs, delay_steps=delay, noise=noise.clone())
        assert torch.allclose(chunk_after_reset, chunk_1, atol=1e-6)


def test_boundary_jerk_continuous_vs_discontinuous() -> None:
    """boundary_jerk is 0.0 for perfectly continuous chunks and > 0 for discontinuities."""
    bsz, horizon, act_dim, delay = 2, 8, 4, 3
    t_grid = torch.linspace(0.0, 1.0, horizon).reshape(1, horizon, 1).expand(bsz, horizon, act_dim)
    prev_chunk = t_grid.clone()
    next_chunk_continuous = t_grid.clone()

    jerk_zero = RTCPolicy.boundary_jerk(prev_chunk, next_chunk_continuous, delay_steps=delay)
    assert torch.allclose(jerk_zero, torch.zeros_like(jerk_zero), atol=1e-6)

    next_chunk_jump = t_grid.clone()
    next_chunk_jump[:, delay:, :] = next_chunk_jump[:, delay:, :] + 2.0
    jerk_pos = RTCPolicy.boundary_jerk(prev_chunk, next_chunk_jump, delay_steps=delay)
    assert (jerk_pos > 0.0).all()
