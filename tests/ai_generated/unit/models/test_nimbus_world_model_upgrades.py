"""Unit tests for Nimbus MeanFlow DiT upgrades and train-vs-inference bug fixes."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.nn.models.visual_prediction.mean_flow import MeanFlow
from Navik_VLA.nn.models.visual_prediction.rgb_frame_predictor import RGBFramePredictor
from Navik_VLA.nn.models.backbones.dit import DiT
from Navik_VLA.nn.blocks.heads import LatentSpatialPrior
from Navik_VLA.visualization.showcase.frame_sampler import (
    sample_frames_and_depth,
    sample_frames_with_steps,
)

_NN_UPGRADE_FILES = [
    Path("src/Navik_VLA/nn/heads/repa_projector.py"),
    Path("src/Navik_VLA/nn/heads/modality_pixel_head.py"),
    Path("src/Navik_VLA/nn/heads/latent_spatial_prior.py"),
    Path("src/Navik_VLA/nn/blocks/spatial_context_cross_attn.py"),
    Path("src/Navik_VLA/nn/blocks/temporal_dit_block.py"),
]
_FORBIDDEN_NN_IMPORTS = ("models", "training", "dual_system", "simulation", "rl")


def test_nn_upgrade_modules_respect_layer_purity() -> None:
    root = Path(__file__).resolve().parents[4]
    for rel in _NN_UPGRADE_FILES:
        tree = ast.parse((root / rel).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for forbidden in _FORBIDDEN_NN_IMPORTS:
                    assert f"Navik_VLA.{forbidden}" not in node.module, f"{rel} imports {node.module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for forbidden in _FORBIDDEN_NN_IMPORTS:
                        assert f"Navik_VLA.{forbidden}" not in alias.name, f"{rel} imports {alias.name}"


def test_upgraded_dit_supports_torch_func_jvp_and_backward() -> None:
    cfg = SimpleNamespace(
        dit_in_channels=4,
        dit_out_channels=4,
        dit_dino_dim=384,
        dit_dino_alignment="repa",
        dit_patch_size=8,
        dit_hidden_size=64,
        dit_depth=4,
        dit_num_heads=4,
        dit_mlp_ratio=2.0,
        dit_max_resolution=32,
        emb_dim=32,
        dit_spatial_highway_channels=3,
        dit_spatial_highway_gate_init=0.1,
        dit_spatial_cross_attn=True,
        dit_temporal_attn=True,
        dit_modality_decoders=True,
        dit_modality_slices={"rgb": (0, 3), "depth": (3, 4)},
    )
    dit = DiT(cfg)
    bsz, n_frames = 2, 2
    z = torch.randn(bsz * n_frames, 4, 16, 16)
    t = torch.rand(bsz * n_frames)
    r = torch.rand(bsz * n_frames) * t
    interval = t - r
    cond = torch.randn(bsz * n_frames, 32)
    hw = torch.randn(bsz * n_frames, 3, 16, 16)
    ctx_tokens = torch.randn(bsz * n_frames, 5, 32)

    out, repa_feats = dit(
        z,
        t,
        cond,
        interval=interval,
        x_highway=hw,
        context_tokens=ctx_tokens,
        num_frames=n_frames,
        return_repa=True,
    )
    assert out.shape == (bsz * n_frames, 4, 16, 16)
    assert repa_feats is not None and repa_feats.shape == (bsz * n_frames, 4, 384)
    (out.square().mean() + repa_feats.square().mean()).backward()
    assert len(dit.modality_heads) == 2
    assert dit.spatial_highway_gate is not None and dit.spatial_highway_gate.item() == pytest.approx(0.1)

    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        _, du_dr = torch.func.jvp(
            lambda x_in, r_in: dit(
                x_in,
                r_in,
                cond,
                interval=t - r_in,
                x_highway=hw,
                context_tokens=ctx_tokens,
                num_frames=n_frames,
            ),
            (z, r),
            (torch.randn_like(z), torch.ones_like(r)),
        )
    assert du_dr.shape == out.shape and torch.isfinite(du_dr).all()


def test_meanflow_warmup_and_bridge_prior_shapes() -> None:
    mf = MeanFlow(ratio=0.4, warmup_steps=100, time_mean=-0.4, time_std=1.0)
    assert mf.effective_ratio(0) == pytest.approx(0.0)
    assert mf.effective_ratio(50) == pytest.approx(0.2)
    assert mf.effective_ratio(100) == pytest.approx(0.4)
    assert mf.effective_ratio(200) == pytest.approx(0.4)

    prior = LatentSpatialPrior(context_dim=32, out_channels=4, hidden_channels=16)
    mu = prior(torch.randn(2, 4, 32), height=16, width=16)
    assert mu.shape == (2, 4, 16, 16)
    assert torch.allclose(mu, torch.zeros_like(mu), atol=1e-6)
    noisy = mf.draw_initial_noise((2, 4, 16, 16), torch.device("cpu"), x_prior=mu, prior_std=0.5)
    assert noisy.shape == (2, 4, 16, 16)


def test_joint_dino_inference_keeps_dino_stream_when_encoder_unloaded(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = NavikVLMConfig(
        img_size=16,
        patch_size=8,
        emb_dim=32,
        dit_patch_size=8,
        dit_hidden_size=32,
        dit_depth=2,
        dit_num_heads=4,
        dit_max_resolution=16,
        dit_num_sample_steps=2,
        world_model_targets=("rgb", "depth", "dino"),
        dit_dino_alignment="joint_flow",
        dino_pretrained=False,
        world_model_prior_bridge=False,
    )
    predictor = RGBFramePredictor(cfg, num_predict_frames=2)
    predictor.dino_encoder = None  # simulates cache precompute unloading DINOv2 from VRAM

    seen_pair_calls: list[bool] = []
    orig_sample_pair = predictor.mean_flow.sample_pair

    def _spy_pair(*args, **kwargs):
        seen_pair_calls.append(True)
        return orig_sample_pair(*args, **kwargs)

    monkeypatch.setattr(predictor.mean_flow, "sample_pair", _spy_pair)

    ctx = torch.randn(1, 4, 32)
    present = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        pred = predictor.predict_future_frames(16, 16, ctx, num_frames=2, present_frame=present)
        assert pred.shape == (1, 2, 4, 16, 16)
        pred_n = predictor.predict_n_future_frames(16, 16, ctx, num_frames=2, present_frame=present)
        assert pred_n["frames"].shape == (1, 1, 2, 4, 16, 16)
    assert len(seen_pair_calls) >= 2


def test_spatial_highway_stays_fixed_to_present_frame_at_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = NavikVLMConfig(
        img_size=16,
        patch_size=8,
        emb_dim=32,
        dit_patch_size=8,
        dit_hidden_size=32,
        dit_depth=2,
        dit_num_heads=4,
        dit_max_resolution=16,
        dit_num_sample_steps=2,
        world_model_targets=("rgb", "depth"),
        dino_pretrained=False,
        world_model_prior_bridge=False,
        dit_spatial_highway_channels=3,
    )
    predictor = RGBFramePredictor(cfg, num_predict_frames=2)
    present = torch.full((1, 3, 16, 16), 0.77)

    observed_highways: list[torch.Tensor] = []
    orig_forward = predictor.dit_rgb.forward

    def _spy_forward(*args, **kwargs):
        hw = kwargs.get("x_highway")
        assert hw is not None, "x_highway must not be None at inference"
        observed_highways.append(hw.detach().clone())
        return orig_forward(*args, **kwargs)

    monkeypatch.setattr(predictor.dit_rgb, "forward", _spy_forward)

    ctx = torch.randn(1, 4, 32)
    with torch.no_grad():
        predictor.predict_n_future_frames(16, 16, ctx, num_frames=2, present_frame=present)
        steps = sample_frames_with_steps(predictor, ctx, present, num_frames=2, num_steps=2)
        assert len(steps) == 3
        rgb_out, depth_out = sample_frames_and_depth(predictor, ctx, present, num_frames=2, num_steps=2)
        assert rgb_out.shape == (1, 2, 3, 16, 16)
        assert depth_out is not None and depth_out.shape == (1, 2, 3, 16, 16)

    assert len(observed_highways) > 0
    for hw in observed_highways:
        assert torch.allclose(hw[0], observed_highways[0][0], atol=1e-5)


def test_compute_loss_repa_bridge_prior_and_cfg_zero_dropout() -> None:
    cfg = NavikVLMConfig(
        img_size=16,
        patch_size=8,
        emb_dim=32,
        dit_patch_size=8,
        dit_hidden_size=32,
        dit_depth=4,
        dit_num_heads=4,
        dit_max_resolution=16,
        dit_num_sample_steps=2,
        world_model_targets=("rgb", "depth", "dino"),
        dit_dino_alignment="repa",
        world_model_prior_bridge=True,
        world_model_prior_std=0.5,
        dit_spatial_cross_attn=True,
        dit_temporal_attn=True,
        dit_modality_decoders=True,
        dit_cfg_dropout_prob=0.0,
        meanflow_ratio=0.5,
        meanflow_warmup_steps=10,
        dino_pretrained=False,
    )
    predictor = RGBFramePredictor(cfg, num_predict_frames=2)
    future_rgb = torch.randn(2, 2, 3, 16, 16)
    future_geom = torch.randn(2, 2, 1, 16, 16)
    geom_valid = torch.ones(2, 2, 1, 16, 16)
    ctx = torch.randn(2, 4, 32)
    action_hiddens = torch.randn(2, 2, 32)
    metrics = predictor.compute_loss(
        future_rgb=future_rgb,
        text_emb=ctx,
        num_frames=2,
        present_frame=torch.randn(2, 3, 16, 16),
        future_geometry=future_geom,
        geometry_valid=geom_valid,
        action_hiddens=action_hiddens,
    )
    assert "loss_dino_flow" in metrics
    assert float(metrics["loss_dino_flow"].item()) >= 0.0
    assert torch.isfinite(metrics["loss_rgb_total"])
    metrics["loss_rgb_total"].backward()
    assert predictor.dit_rgb.repa_projector is not None
    assert any(p.grad is not None for p in predictor.dit_rgb.repa_projector.parameters())
