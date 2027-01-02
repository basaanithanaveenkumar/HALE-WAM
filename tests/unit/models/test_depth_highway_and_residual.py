"""Unit tests for DiT present-frame spatial highway, depth_residual, TGM loss, and action_dim_mask."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from Navik_VLA.data.generation.geometry_encoding import decode_depth
from Navik_VLA.nn.models.visual_prediction.frame_target_assembler import assemble_world_targets
from Navik_VLA.losses.objectives.temporal_gradient_loss import TemporalGradientMatchingLoss
from Navik_VLA.nn.models.visual_prediction.world_model_targets import WorldModelTargets
from Navik_VLA.nn.models.backbones.dit import DiT


def test_dit_spatial_highway_zero_init_and_grad() -> None:
    cfg = SimpleNamespace(
        dit_in_channels=2,
        dit_out_channels=2,
        dit_patch_size=8,
        dit_hidden_size=64,
        dit_depth=1,
        dit_num_heads=4,
        dit_mlp_ratio=2.0,
        dit_max_resolution=32,
        dit_time_freq_dim=32,
        emb_dim=32,
        dit_spatial_highway_channels=3,
    )
    dit = DiT(cfg)
    x = torch.randn(2, 2, 32, 32)
    t = torch.rand(2)
    ctx = torch.randn(2, 32)
    hw = torch.randn(2, 3, 32, 32)

    out_no_hw = dit(x, t, ctx)
    out_with_hw = dit(x, t, ctx, x_highway=hw)
    # Zero-initialized gate preserves exact output at step 0.
    torch.testing.assert_close(out_no_hw, out_with_hw)

    # Opening the gate propagates highway signal.
    with torch.no_grad():
        dit.spatial_highway_gate.fill_(1.0)
        dit.unpatch_embed.weight.normal_(std=0.05)
    out_opened = dit(x, t, ctx, x_highway=hw)
    assert not torch.allclose(dit(x, t, ctx), out_opened)


def test_depth_residual_target_assembly_and_tgm_loss() -> None:
    spec = WorldModelTargets(["rgb", "depth", "depth_residual", "dino"])
    assert spec.has_depth_residual is True
    assert spec.channels == 5
    assert spec.slice("depth") == slice(3, 4)
    assert spec.slice("depth_residual") == slice(4, 5)

    fut_rgb = torch.randn(2, 4, 3, 16, 16)
    fut_geom = torch.randn(2, 4, 4, 16, 16)
    fut_dr = torch.full((2, 4, 1, 16, 16), 0.25)
    valid = torch.ones(2, 4, 1, 16, 16)

    stacked, v_out = assemble_world_targets(
        spec,
        future_rgb=fut_rgb,
        num_frames=4,
        future_geometry=fut_geom,
        geometry_valid=valid,
        future_depth_residual=fut_dr,
    )
    assert stacked.shape == (2, 4, 5, 16, 16)
    assert v_out is not None and v_out.shape == (2, 4, 1, 16, 16)
    torch.testing.assert_close(stacked[:, :, 4:5], fut_dr)

    tgm = TemporalGradientMatchingLoss()
    assert tgm(fut_dr, fut_dr, valid).item() == 0.0
    shifted = fut_dr.clone()
    shifted[:, 1:] += 0.5
    assert tgm(shifted, fut_dr, valid).item() > 0.0


def test_decode_depth_clamps_extreme_log_depth() -> None:
    extreme = torch.tensor([-100.0, 0.0, 100.0])
    decoded = decode_depth(extreme)
    assert torch.isfinite(decoded).all()
    assert decoded.min().item() >= 0.05
    assert decoded.max().item() <= 50.0
