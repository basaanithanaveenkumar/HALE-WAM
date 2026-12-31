"""Tests for RTCChunkSampler in training_time and inference_inpaint modes."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from Halo_VLA.rl.algorithms.rtc.rtc_chunk_sampler import RTCChunkSampler
from Halo_VLA.rl.algorithms.rtc.rtc_config import RTCConfig


class _TinyChunkActor(nn.Module):
    """Minimal chunk velocity actor returning [B, H, A]."""

    def __init__(self, act_dim: int = 4, obs_dim: int = 6) -> None:
        super().__init__()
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


def test_training_time_mode_locks_committed_prefix() -> None:
    """In training_time mode, output[:, :delay_steps] equals prefix_actions[:, :delay_steps]."""
    torch.manual_seed(0)
    bsz, horizon, act_dim, obs_dim, delay = 2, 8, 4, 6, 3
    actor = _TinyChunkActor(act_dim=act_dim, obs_dim=obs_dim)
    cfg = RTCConfig(chunk_size=horizon, num_flow_steps=4, mode="training_time")
    sampler = RTCChunkSampler.from_config(cfg)

    obs = torch.randn(bsz, obs_dim)
    prefix_actions = torch.randn(bsz, delay, act_dim)
    noise = torch.randn(bsz, horizon, act_dim)

    with torch.no_grad():
        chunk = sampler.sample(
            actor,
            obs,
            action_dim=act_dim,
            prefix_actions=prefix_actions,
            delay_steps=delay,
            mode="training_time",
            noise=noise,
        )

    assert chunk.shape == (bsz, horizon, act_dim)
    assert torch.isfinite(chunk).all()
    assert torch.allclose(chunk[:, :delay, :], prefix_actions, atol=1e-6)


def test_inference_inpaint_mode_output_shape_and_finite() -> None:
    """In inference_inpaint mode, sample returns finite [B, H, A] chunks."""
    torch.manual_seed(1)
    bsz, horizon, act_dim, obs_dim, delay = 2, 8, 4, 6, 3
    actor = _TinyChunkActor(act_dim=act_dim, obs_dim=obs_dim)
    sampler = RTCChunkSampler(
        chunk_size=horizon,
        num_flow_steps=4,
        soft_mask_decay=1.0,
        guidance_weight=0.5,
        mode="inference_inpaint",
    )

    obs = torch.randn(bsz, obs_dim)
    prefix_actions = torch.randn(bsz, 5, act_dim)
    noise = torch.randn(bsz, horizon, act_dim)

    with torch.no_grad():
        chunk = sampler.sample(
            actor,
            obs,
            action_dim=act_dim,
            prefix_actions=prefix_actions,
            delay_steps=delay,
            mode="inference_inpaint",
            noise=noise,
        )

    assert chunk.shape == (bsz, horizon, act_dim)
    assert torch.isfinite(chunk).all()


@pytest.mark.parametrize("mode", ["training_time", "inference_inpaint"])
def test_sampler_deterministic_with_fixed_noise(mode: str) -> None:
    """Sampling twice with identical noise produces identical chunks."""
    torch.manual_seed(2)
    bsz, horizon, act_dim, obs_dim, delay = 2, 8, 4, 6, 2
    actor = _TinyChunkActor(act_dim=act_dim, obs_dim=obs_dim)
    sampler = RTCChunkSampler(chunk_size=horizon, num_flow_steps=4, mode=mode)  # type: ignore[arg-type]

    obs = torch.randn(bsz, obs_dim)
    prefix_actions = torch.randn(bsz, 4, act_dim)
    noise = torch.randn(bsz, horizon, act_dim)

    with torch.no_grad():
        chunk_a = sampler.sample(actor, obs, action_dim=act_dim, prefix_actions=prefix_actions, delay_steps=delay, noise=noise.clone())
        chunk_b = sampler.sample(actor, obs, action_dim=act_dim, prefix_actions=prefix_actions, delay_steps=delay, noise=noise.clone())

    assert torch.allclose(chunk_a, chunk_b, atol=0.0)
