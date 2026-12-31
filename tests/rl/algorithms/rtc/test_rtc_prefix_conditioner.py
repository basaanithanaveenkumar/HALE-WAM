"""Tests for RTCPrefixConditioner prefix masking, CFM loss, and validation."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from Halo_VLA.rl.algorithms.rtc.rtc_config import RTCConfig
from Halo_VLA.rl.algorithms.rtc.rtc_prefix_conditioner import RTCPrefixConditioner


class _TinyChunkActor(nn.Module):
    """Minimal chunk velocity actor mapping (x_t [B, H, A], t [B], obs [B, O]) -> [B, H, A]."""

    def __init__(self, chunk_size: int = 8, act_dim: int = 4, obs_dim: int = 6) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.act_dim = act_dim
        self.obs_dim = obs_dim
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


def test_prepare_batch_keeps_prefix_clean_and_masks_postfix() -> None:
    """Committed prefix steps remain x_1 and postfix_mask zeros them out."""
    torch.manual_seed(0)
    cfg = RTCConfig(chunk_size=8, min_prefix_steps=1, max_prefix_steps=4, prefix_dropout=0.0)
    cond = RTCPrefixConditioner.from_config(cfg)

    x_1 = torch.randn(3, 8, 4)
    prefix_lens = torch.tensor([2, 0, 4], dtype=torch.long)
    batch = cond.prepare_batch(x_1, prefix_lens=prefix_lens)

    x_t = batch["x_t"]
    prefix_mask = batch["prefix_mask"]
    postfix_mask = batch["postfix_mask"]

    assert x_t.shape == x_1.shape
    assert prefix_mask.shape == (3, 8, 1)
    assert postfix_mask.shape == (3, 8, 1)

    for b, d in enumerate(prefix_lens.tolist()):
        if d > 0:
            assert torch.allclose(x_t[b, :d], x_1[b, :d], atol=0.0)
            assert torch.all(prefix_mask[b, :d] == 1.0)
            assert torch.all(postfix_mask[b, :d] == 0.0)
        assert torch.all(prefix_mask[b, d:] == 0.0)
        assert torch.all(postfix_mask[b, d:] == 1.0)


def test_compute_loss_gradients_flow() -> None:
    """CFM loss is finite and backpropagates non-zero gradients to the actor."""
    torch.manual_seed(1)
    actor = _TinyChunkActor(chunk_size=8, act_dim=4, obs_dim=6)
    cond = RTCPrefixConditioner(chunk_size=8, min_prefix_steps=1, max_prefix_steps=3, prefix_dropout=0.0)

    obs = torch.randn(4, 6)
    x_1 = torch.randn(4, 8, 4)
    prefix_lens = torch.tensor([1, 2, 3, 2], dtype=torch.long)

    out = cond.compute_loss(actor, obs, x_1, prefix_lens=prefix_lens)
    loss = out["loss"]
    assert loss.ndim == 0
    assert torch.isfinite(loss)

    loss.backward()
    grads = [p.grad for p in actor.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert any(g.abs().sum().item() > 0.0 for g in grads)


def test_invalid_shapes_raise_value_error() -> None:
    """Invalid x_1 rank or mismatched chunk_size raises ValueError."""
    cond = RTCPrefixConditioner(chunk_size=8, min_prefix_steps=0, max_prefix_steps=4)

    with pytest.raises(ValueError):
        cond.prepare_batch(torch.randn(4, 4))

    with pytest.raises(ValueError):
        cond.prepare_batch(torch.randn(4, 6, 4))
