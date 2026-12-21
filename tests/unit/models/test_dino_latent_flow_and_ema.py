"""Unit tests for joint DINOv2 patch-token MeanFlow and ModelEMA dual best checkpoints."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from torch import nn

from Halo_VLA.core.config import HaloVLMConfig
from Halo_VLA.core.config.run_config import load_vla_config
from Halo_VLA.nn.models.visual_prediction.rgb_frame_predictor import RGBFramePredictor
from Halo_VLA.nn.models.visual_prediction.world_model_targets import WorldModelTargets
from Halo_VLA.training.checkpoint_manager import CheckpointManager
from Halo_VLA.training.model_ema import ModelEMA


def test_world_model_targets_supports_dino_alongside_spatial() -> None:
    targets = WorldModelTargets(["depth", "normal", "optical_flow", "dino"])
    assert targets.channels == 6
    assert targets.has_dino is True
    assert targets.dino_dim == 384
    assert targets.slice("depth") == slice(0, 1)
    assert targets.slice("normal") == slice(1, 4)
    assert targets.slice("optical_flow") == slice(4, 6)


def test_dit_and_meanflow_joint_dino_loss_and_sample() -> None:
    cfg = HaloVLMConfig(
        img_size=32,
        patch_size=16,
        emb_dim=64,
        dit_patch_size=16,
        dit_hidden_size=64,
        dit_depth=1,
        dit_num_heads=4,
        dit_max_resolution=32,
        dit_num_sample_steps=2,
        world_model_targets=("depth", "dino"),
        dit_dino_alignment="joint_flow",
        dino_pretrained=False,
        dino_loss_weight=1.0,
        meanflow_ratio=0.5,
    )
    predictor = RGBFramePredictor(cfg, num_frames=2) if False else RGBFramePredictor(cfg, num_predict_frames=2)
    assert predictor.dino_encoder is not None
    assert all(not p.requires_grad for p in predictor.dino_encoder.parameters())

    future_rgb = torch.randn(2, 2, 3, 32, 32)
    future_geom = torch.randn(2, 2, 4, 32, 32)
    geom_valid = torch.ones(2, 2, 1, 32, 32, dtype=torch.float32)
    text_emb = torch.randn(2, 4, 64)
    metrics = predictor.compute_loss(
        future_rgb=future_rgb,
        text_emb=text_emb,
        num_frames=2,
        future_geometry=future_geom,
        geometry_valid=geom_valid,
    )
    assert "loss_dino_flow" in metrics
    assert torch.isfinite(metrics["loss_rgb_total"])
    metrics["loss_rgb_total"].backward()
    assert predictor.dit_rgb.dino_embed is not None and predictor.dit_rgb.dino_embed.weight.grad is not None
    assert predictor.dit_rgb.dino_head is not None and predictor.dit_rgb.dino_head.weight.grad is not None

    with torch.no_grad():
        sampled = predictor.predict_future_frames(32, 32, text_emb, num_frames=2, num_steps=2)
    assert sampled.shape == (2, 2, 1, 32, 32)


def test_model_ema_and_dual_best_checkpoints() -> None:
    model = nn.Sequential(nn.Linear(4, 4))
    ema = ModelEMA(model, decay=0.999)
    w_init = model[0].weight.detach().clone()

    with torch.no_grad():
        model[0].weight.add_(1.0)
    ema.update(model)

    w_raw = model[0].weight.detach().clone()
    assert not torch.allclose(w_raw, ema.shadow["0.weight"])

    with ema.apply(model):
        assert torch.allclose(model[0].weight, ema.shadow["0.weight"])
    assert torch.allclose(model[0].weight, w_raw)
    assert not torch.allclose(w_init, ema.shadow["0.weight"])

    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    with tempfile.TemporaryDirectory() as td:
        mgr = CheckpointManager(Path(td), keep_last=1)
        mgr.save(1, 1, {"test": True}, model, opt, sched, scaler, metric=0.5, ema=ema)
        raw_ckpt = torch.load(Path(td) / "halo_vla_best.pt", map_location="cpu", weights_only=False)
        ema_ckpt = torch.load(Path(td) / "halo_vla_best_ema.pt", map_location="cpu", weights_only=False)
        assert torch.allclose(raw_ckpt["model_state_dict"]["0.weight"], w_raw)
        assert torch.allclose(ema_ckpt["model_state_dict"]["0.weight"], ema.shadow["0.weight"])


def test_master_configs_enable_dino_and_ema() -> None:
    for path in ("configs/nimbus/pretrain.yaml", "configs/nimbus/midtrain.yaml"):
        cfg = load_vla_config(path)
        assert "dino" in cfg.model.world_model.targets
        assert cfg.train.ema_decay == 0.999
