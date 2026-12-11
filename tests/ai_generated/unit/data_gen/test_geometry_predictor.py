"""The world model with geometry targets: seven channels in, seven out, and a loss that trains them."""

import pytest
import torch

from Halo_VLA.config import HaloVLMConfig
from Halo_VLA.exceptions import ModelInputError
from Halo_VLA.models.visual_prediction import VisualDiTPredictor


def build(geometry: bool):
    cfg = HaloVLMConfig(world_model_geometry=geometry, dit_depth=1, dit_hidden_size=32, dit_num_heads=4,
                        emb_dim=32, dit_patch_size=8, dit_max_resolution=32)
    cfg.img_mean, cfg.img_std = (0.5,) * 3, (0.5,) * 3
    return VisualDiTPredictor(cfg, num_predict_frames=2).train()


def batch(size=32):
    return torch.randn(2, 2, 3, size, size), torch.randn(2, 2, 4, size, size), torch.ones(2, 2, 1, size, size)


def test_geometry_loss_trains_the_seven_channel_dit():
    model = build(True)
    rgb, geo, valid = batch()
    out = model.compute_loss(rgb, torch.randn(2, 32), num_frames=2, last_context_frame=torch.randn(2, 3, 32, 32),
                             future_geometry=geo, geometry_valid=valid, perceptual_weight=0.0)
    for key in ("loss_depth", "loss_normal", "loss_consistency", "loss_geometry"):
        assert key in out
    out["loss_rgb_total"].backward()
    assert model.dit_rgb.unpatch_embed.weight.grad is not None
    assert model.eval().predict_future_frames(32, 32, torch.randn(1, 32), num_frames=2).shape == (1, 2, 7, 32, 32)


def test_rgb_only_model_is_unchanged_and_ignores_geometry_keys():
    model = build(False)
    rgb, _, _ = batch()
    out = model.compute_loss(rgb, torch.randn(2, 32), num_frames=2, last_context_frame=torch.randn(2, 3, 32, 32),
                             perceptual_weight=0.0)
    assert "loss_depth" not in out
    assert model.eval().predict_future_frames(32, 32, torch.randn(1, 32), num_frames=2).shape == (1, 2, 3, 32, 32)


def test_geometry_model_without_labels_fails_clearly():
    rgb, _, _ = batch()
    with pytest.raises(ModelInputError):
        build(True).compute_loss(rgb, torch.randn(2, 32), num_frames=2)


def test_showcase_sampler_draws_rgb_from_a_geometry_model():
    # Regression: the training-time film crashed because it drew 3-channel noise for a 7-channel DiT.
    from Halo_VLA.visualization.showcase.frame_sampler import sample_frames_with_steps

    model = build(True).eval()
    states = sample_frames_with_steps(model, torch.randn(1, 32), torch.randn(1, 3, 32, 32), num_frames=2, num_steps=2)
    assert len(states) == 3
    assert all(state.shape == (1, 2, 3, 32, 32) for state in states)


def test_dit_warns_when_tokens_are_narrower_than_patches():
    # 8 * 8 * 7 = 448 values per patch do not fit a 32-wide token: samples would keep residual noise.
    from loguru import logger

    messages = []
    handler = logger.add(messages.append, level="WARNING")
    try:
        build(True)
    finally:
        logger.remove(handler)
    assert any("narrower than their patches" in str(m) for m in messages)
