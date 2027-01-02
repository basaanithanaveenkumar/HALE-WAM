"""Unit tests for RGBFramePredictor pure DINOv2 PCA latent rectified flow mode."""

from __future__ import annotations

import torch

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.nn.models.visual_prediction.rgb_frame_predictor import RGBFramePredictor


def _make_dino_latent_flow_config(*, temporal_stack: int = 1) -> NavikVLMConfig:
    """Build a minimal NavikVLMConfig configured for dino_latent_flow."""
    return NavikVLMConfig(
        img_size=32,
        patch_size=8,
        emb_dim=64,
        dit_patch_size=8,
        dit_hidden_size=64,
        dit_depth=2,
        dit_num_heads=4,
        dit_max_resolution=32,
        dit_num_sample_steps=2,
        dit_decoder_type="dino_latent_flow",
        dit_dino_pca_dim=16,
        dit_dino_temporal_stack=temporal_stack,
        dit_timestep_shift=5.0,
        world_model_targets=("dino",),
        num_world_tokens_per_frame=2,
        dino_pretrained=False,
    )


def test_dino_latent_flow_compute_loss_pure_flow_and_intermediate_features() -> None:
    """Req 3: compute_loss computes pure PCA DINO flow loss with world_video_query_hiddens and backprops."""
    torch.manual_seed(20)
    predictor = RGBFramePredictor(_make_dino_latent_flow_config(temporal_stack=1), num_predict_frames=2)

    assert predictor.dino_pixel_decoder is None
    assert predictor.uses_dino_latent_flow is True

    batch_size, num_frames, height, width = 2, 2, 32, 32
    future_rgb = torch.randn(batch_size, num_frames, 3, height, width)
    text_emb = torch.randn(batch_size, 4, 64)
    world_queries = torch.randn(batch_size, num_frames * 2, 64, requires_grad=True)

    metrics = predictor.compute_loss(
        future_rgb=future_rgb,
        text_emb=text_emb,
        num_frames=num_frames,
        world_video_query_hiddens=world_queries,
    )

    assert isinstance(metrics, dict)
    assert "loss_dino" in metrics and "loss_rgb_total" in metrics
    assert torch.isfinite(metrics["loss_dino"])
    assert torch.isfinite(metrics["loss_rgb_total"])
    torch.testing.assert_close(metrics["loss_dino"], metrics["loss_rgb_total"])

    for aux_key in ("loss_rgb", "loss_ssim", "loss_edge", "loss_repa", "loss_depth"):
        if aux_key in metrics:
            assert float(metrics[aux_key]) == 0.0, f"expected zero {aux_key}, got {metrics[aux_key]}"

    assert "dit_intermediate_features" in metrics
    inter = metrics["dit_intermediate_features"]
    if isinstance(inter, torch.Tensor):
        assert inter.numel() > 0 and torch.isfinite(inter).all()
    else:
        assert len(inter) > 0
        assert all(isinstance(t, torch.Tensor) and t.numel() > 0 and torch.isfinite(t).all() for t in inter)

    metrics["loss_rgb_total"].backward()
    dit_grads = [p.grad for p in predictor.dit_rgb.parameters() if p.grad is not None]
    assert dit_grads, "Expected gradients flowing into dit_rgb"
    assert all(torch.isfinite(g).all() for g in dit_grads)
    assert any(g.abs().sum().item() > 0.0 for g in dit_grads)


def test_dino_latent_flow_compute_loss_without_world_queries() -> None:
    """Req 3: compute_loss handles world_video_query_hiddens=None cleanly."""
    torch.manual_seed(21)
    predictor = RGBFramePredictor(_make_dino_latent_flow_config(temporal_stack=1), num_predict_frames=2)

    metrics = predictor.compute_loss(
        future_rgb=torch.randn(2, 2, 3, 32, 32),
        text_emb=torch.randn(2, 4, 64),
        num_frames=2,
        world_video_query_hiddens=None,
    )
    assert torch.isfinite(metrics["loss_dino"])
    torch.testing.assert_close(metrics["loss_dino"], metrics["loss_rgb_total"])


def test_dino_latent_flow_predict_future_frames_shape_and_determinism() -> None:
    """Req 3: predict_future_frames returns DINO latent tensors (B, F, pca_dim*stack, rows, cols) without pixel decoder."""
    torch.manual_seed(22)
    predictor = RGBFramePredictor(_make_dino_latent_flow_config(temporal_stack=1), num_predict_frames=2)
    assert predictor.dino_pixel_decoder is None

    batch_size, num_frames, height, width = 2, 2, 32, 32
    text_emb = torch.randn(batch_size, 4, 64)
    world_queries = torch.randn(batch_size, num_frames * 2, 64)

    with torch.no_grad():
        torch.manual_seed(100)
        latents_a = predictor.predict_future_frames(
            height,
            width,
            text_emb,
            num_frames=num_frames,
            num_steps=2,
            world_video_query_hiddens=world_queries,
        )
        torch.manual_seed(100)
        latents_b = predictor.predict_future_frames(
            height,
            width,
            text_emb,
            num_frames=num_frames,
            num_steps=2,
            world_video_query_hiddens=world_queries,
        )

    assert latents_a.shape == (batch_size, num_frames, 16, 4, 4)
    assert torch.isfinite(latents_a).all()
    assert torch.equal(latents_a, latents_b)


def test_dino_latent_flow_temporal_stack_two_with_four_frames() -> None:
    """Req 3: temporal_stack=2 with F=4 frames yields 2 latent groups of 2*16=32 channels."""
    torch.manual_seed(23)
    predictor = RGBFramePredictor(_make_dino_latent_flow_config(temporal_stack=2), num_predict_frames=4)
    assert predictor.dino_pixel_decoder is None
    assert predictor.uses_dino_latent_flow is True

    batch_size, num_frames, height, width = 2, 4, 32, 32
    future_rgb = torch.randn(batch_size, num_frames, 3, height, width)
    text_emb = torch.randn(batch_size, 4, 64)
    world_queries = torch.randn(batch_size, num_frames * 2, 64)

    metrics = predictor.compute_loss(
        future_rgb=future_rgb,
        text_emb=text_emb,
        num_frames=num_frames,
        world_video_query_hiddens=world_queries,
    )
    assert torch.isfinite(metrics["loss_dino"])
    torch.testing.assert_close(metrics["loss_dino"], metrics["loss_rgb_total"])

    metrics["loss_rgb_total"].backward()
    dit_grads = [p.grad for p in predictor.dit_rgb.parameters() if p.grad is not None]
    assert dit_grads and any(g.abs().sum().item() > 0.0 for g in dit_grads)

    with torch.no_grad():
        latents = predictor.predict_future_frames(
            height,
            width,
            text_emb,
            num_frames=num_frames,
            num_steps=2,
            world_video_query_hiddens=world_queries,
        )

    assert latents.shape == (batch_size, 2, 32, 4, 4)
    assert torch.isfinite(latents).all()
