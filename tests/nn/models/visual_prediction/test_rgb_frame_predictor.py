"""Unit tests for RGBFramePredictor with the dino_latent_decoder world-model head."""

from __future__ import annotations

import torch

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.nn.models.visual_prediction.rgb_frame_predictor import RGBFramePredictor


def _make_dino_latent_config() -> NavikVLMConfig:
    """Build a minimal NavikVLMConfig using dino_latent_decoder."""
    return NavikVLMConfig(
        img_size=32,
        patch_size=8,
        emb_dim=64,
        dit_patch_size=8,
        dit_hidden_size=64,
        dit_depth=1,
        dit_num_heads=4,
        dit_max_resolution=32,
        dit_num_sample_steps=2,
        dit_decoder_type="dino_latent_decoder",
        dit_spatial_highway_channels=3,
        world_model_targets=("rgb", "depth", "dino"),
        dino_pretrained=False,
        dino_loss_weight=0.5,
        geometry_loss_weight=1.0,
        meanflow_ratio=0.5,
    )


def test_dino_latent_decoder_compute_loss_returns_dict_and_backprops() -> None:
    """compute_loss must return a metrics dict with finite losses and flow grads to both modules."""
    predictor = RGBFramePredictor(_make_dino_latent_config(), num_predict_frames=2)
    assert predictor.uses_dino_latent_dit is True
    assert predictor.dino_pixel_decoder is not None

    batch_size, num_frames, height, width = 2, 2, 32, 32
    future_rgb = torch.randn(batch_size, num_frames, 3, height, width)
    future_geom = torch.randn(batch_size, num_frames, 1, height, width)
    geom_valid = torch.ones(batch_size, num_frames, 1, height, width, dtype=torch.float32)
    present_frame = torch.randn(batch_size, 3, height, width)
    text_emb = torch.randn(batch_size, 4, 64)

    metrics = predictor.compute_loss(
        future_rgb=future_rgb,
        text_emb=text_emb,
        num_frames=num_frames,
        future_geometry=future_geom,
        geometry_valid=geom_valid,
        present_frame=present_frame,
    )

    assert isinstance(metrics, dict)
    for key in ("loss_rgb_total", "loss_rgb", "loss_dino", "loss_depth", "loss_rgb_flow_mse"):
        assert key in metrics, f"missing key {key}"
        assert torch.isfinite(metrics[key]), f"non-finite {key}: {metrics[key]}"

    metrics["loss_rgb_total"].backward()
    assert predictor.dit_rgb.patch_embed.weight.grad is not None
    assert predictor.dino_pixel_decoder.in_proj[0].weight.grad is not None


def test_dino_latent_decoder_sampling_methods() -> None:
    """predict_future_frames and predict_n_future_frames must sample in DINO latent space."""
    predictor = RGBFramePredictor(_make_dino_latent_config(), num_predict_frames=2)
    batch_size, num_frames, height, width = 2, 2, 32, 32
    present_frame = torch.randn(batch_size, 3, height, width)
    text_emb = torch.randn(batch_size, 4, 64)

    with torch.no_grad():
        sampled = predictor.predict_future_frames(
            height,
            width,
            text_emb,
            num_frames=num_frames,
            num_steps=2,
            present_frame=present_frame,
        )
    assert sampled.shape == (batch_size, num_frames, 4, height, width)
    assert torch.isfinite(sampled).all()

    with torch.no_grad():
        multi = predictor.predict_n_future_frames(
            height,
            width,
            text_emb,
            n_hypotheses=2,
            num_frames=num_frames,
            num_steps=2,
            present_frame=present_frame,
        )
    assert multi["frames"].shape == (batch_size, 2, num_frames, 4, height, width)
    assert torch.isfinite(multi["frames"]).all()
