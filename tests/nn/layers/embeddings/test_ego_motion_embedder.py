"""Unit tests for EgoMotionEmbedder."""

from __future__ import annotations

import torch

from Navik_VLA.core.registry import LAYERS
from Navik_VLA.nn.layers.embeddings.ego_motion_embedder import EgoMotionEmbedder


def test_ego_motion_embedder_registered() -> None:
    assert "ego_motion_embedder" in LAYERS
    assert LAYERS.get("ego_motion_embedder") is EgoMotionEmbedder


def test_ego_motion_embedder_zero_init_identity() -> None:
    layer = EgoMotionEmbedder(in_dim=6, out_dim=64, hidden_dim=32)
    twist = torch.randn(4, 6)
    out = layer(twist)
    assert out.shape == (4, 64)
    assert torch.allclose(out, torch.zeros_like(out))


def test_ego_motion_embedder_gradients_flow() -> None:
    layer = EgoMotionEmbedder(in_dim=6, out_dim=64, hidden_dim=32)
    twist = torch.randn(4, 6, requires_grad=True)
    out = layer(twist)
    loss = out.pow(2).sum()
    loss.backward()
    assert layer.output_projection.weight.grad is not None
    assert layer.output_projection.bias.grad is not None
