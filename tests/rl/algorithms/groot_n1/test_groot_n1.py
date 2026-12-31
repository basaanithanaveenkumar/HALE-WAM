"""Tests for the GR00T N1 dual-system cross-embodiment flow policy."""
from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from Halo_VLA.rl.algorithms.groot_n1.embodiment_adapter import EmbodimentAdapter
from Halo_VLA.rl.algorithms.groot_n1.groot_n1_config import GrootN1Config
from Halo_VLA.rl.algorithms.groot_n1.groot_n1_policy import GrootN1Policy
from Halo_VLA.rl.registry import ALGORITHMS


def _small_config(**overrides: object) -> GrootN1Config:
    defaults: dict[str, object] = {
        "vlm_dim": 16,
        "hidden_dim": 32,
        "chunk_size": 4,
        "num_layers": 1,
        "num_heads": 4,
        "num_flow_steps": 3,
    }
    defaults.update(overrides)
    return GrootN1Config(**defaults)


def test_groot_n1_config_validation() -> None:
    """GrootN1Config validates hidden_dim % num_heads == 0 and default embodiments."""
    cfg = _small_config()
    assert cfg.embodiment_dims["bimanual_panda"] == (33, 16)
    assert cfg.embodiment_dims["aloha"] == (14, 14)

    with pytest.raises(ValidationError):
        _small_config(hidden_dim=30, num_heads=4)

    with pytest.raises(ValidationError):
        _small_config(embodiment_dims={"invalid": (0, 8)})


def test_groot_n1_registry() -> None:
    """GrootN1Policy is registered under 'groot_n1' in ALGORITHMS."""
    assert ALGORITHMS.get("groot_n1") is GrootN1Policy


def test_embodiment_adapter_shapes_and_gradients() -> None:
    """EmbodimentAdapter encodes state/action chunks and decodes velocity with grads."""
    torch.manual_seed(0)
    adapter = EmbodimentAdapter(state_dim=14, act_dim=14, hidden_dim=32)
    state = torch.randn(3, 14, requires_grad=True)
    x_t = torch.randn(3, 4, 14, requires_grad=True)

    state_tok, act_tok = adapter(state, x_t)
    assert state_tok.shape == (3, 32)
    assert act_tok.shape == (3, 4, 32)

    vel = adapter.decode_velocity(act_tok)
    assert vel.shape == (3, 4, 14)

    (state_tok.sum() + vel.sum()).backward()
    assert state.grad is not None and torch.isfinite(state.grad).all()
    assert x_t.grad is not None and torch.isfinite(x_t.grad).all()


@pytest.mark.parametrize(
    ("embodiment", "state_dim", "act_dim"),
    [
        ("bimanual_panda", 33, 16),
        ("aloha", 14, 14),
    ],
)
def test_groot_n1_policy_across_embodiments(
    embodiment: str, state_dim: int, act_dim: int
) -> None:
    """velocity, compute_cfm_loss, sample_chunk, and forward work for both embodiments."""
    torch.manual_seed(1)
    cfg = _small_config()
    policy = GrootN1Policy(cfg)
    batch_size = 2
    vlm_tokens = torch.randn(batch_size, 5, cfg.vlm_dim)
    state = torch.randn(batch_size, state_dim)
    actions = torch.randn(batch_size, cfg.chunk_size, act_dim)
    t = torch.rand(batch_size)

    vel = policy.velocity(actions, t, vlm_tokens, state, embodiment=embodiment)
    assert vel.shape == (batch_size, cfg.chunk_size, act_dim)
    assert torch.isfinite(vel).all()

    policy.zero_grad()
    loss = policy.compute_cfm_loss(vlm_tokens, state, actions, embodiment=embodiment)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0.0
        for p in policy.parameters()
    )

    gen1 = torch.Generator().manual_seed(9)
    gen2 = torch.Generator().manual_seed(9)
    chunk1 = policy.sample_chunk(
        vlm_tokens, state, embodiment=embodiment, num_steps=2, generator=gen1
    )
    chunk2 = policy.sample_chunk(
        vlm_tokens, state, embodiment=embodiment, num_steps=2, generator=gen2
    )
    assert chunk1.shape == (batch_size, cfg.chunk_size, act_dim)
    assert torch.allclose(chunk1, chunk2)

    fwd = policy(vlm_tokens, state, embodiment=embodiment)
    assert fwd.shape == (batch_size, cfg.chunk_size, act_dim)
    assert torch.isfinite(fwd).all()


def test_groot_n1_policy_unknown_embodiment_raises() -> None:
    """Unknown embodiment names raise ValueError or KeyError across all entry points."""
    cfg = _small_config()
    policy = GrootN1Policy(cfg)
    vlm_tokens = torch.randn(2, 3, cfg.vlm_dim)
    state = torch.randn(2, 14)
    actions = torch.randn(2, cfg.chunk_size, 14)
    t = torch.rand(2)

    with pytest.raises((ValueError, KeyError)):
        policy.velocity(actions, t, vlm_tokens, state, embodiment="unknown_robot")

    with pytest.raises((ValueError, KeyError)):
        policy.compute_cfm_loss(vlm_tokens, state, actions, embodiment="unknown_robot")

    with pytest.raises((ValueError, KeyError)):
        policy.sample_chunk(vlm_tokens, state, embodiment="unknown_robot")

    with pytest.raises((ValueError, KeyError)):
        policy(vlm_tokens, state, embodiment="unknown_robot")
