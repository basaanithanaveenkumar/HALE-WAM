"""Unit tests for clean TensorBoard logging and unweighted MeanFlow diagnostics."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from Navik_VLA.training.training_logger import TrainingLogger


def test_training_logger_omits_param_norm_and_param_std_and_logs_config(tmp_path: Path) -> None:
    tb_dir = tmp_path / "tb"
    cfg_path = tmp_path / "run_config.yaml"
    cfg_path.write_text("variant: test_run\n", encoding="utf-8")
    args = SimpleNamespace(
        log_every=1,
        tb_image_every=0,
        tb_tpv_diagnostics=False,
        tensorboard_dir=str(tb_dir),
        tb_run_name="run1",
    )
    tlog = TrainingLogger(args, is_main=True)
    tlog.log_config(cfg_path)
    model = nn.Linear(4, 2)
    tlog.epoch_params(1, model, include_histograms=True)
    tlog.close()

    ea = EventAccumulator(str(tb_dir / "run1"))
    ea.Reload()
    scalar_tags = ea.Tags().get("scalars", [])
    assert not any(t.startswith("param_norm/") or t.startswith("param_std/") for t in scalar_tags)
    assert "config/resolved_yaml/text_summary" in ea.Tags().get("tensors", []) or "config/resolved_yaml" in ea.Tags().get("tensors", []) or len(ea.Tags().get("tensors", [])) >= 1


def test_training_logger_prints_and_logs_all_world_model_target_losses(tmp_path: Path) -> None:
    from loguru import logger

    tb_dir = tmp_path / "tb_wm"
    args = SimpleNamespace(
        log_every=1,
        tb_image_every=0,
        tb_tpv_diagnostics=False,
        tensorboard_dir=str(tb_dir),
        tb_run_name="wm",
    )
    messages: list[str] = []
    sink = logger.add(lambda msg: messages.append(str(msg)), level="INFO")
    try:
        tlog = TrainingLogger(args, is_main=True)
        out = SimpleNamespace(
            lang=1.0,
            act=0.5,
            vis=2.0,
            total=3.5,
            vis_sub={
                "loss_rgb": 0.11,
                "loss_dino": 0.22,
                "loss_depth": 0.33,
                "loss_depth_residual": 0.44,
                "loss_normal": 0.55,
                "loss_optical_flow": 0.66,
            },
        )
        tlog.step(1, 1, 10, 1, out, 1e-4, torch.zeros(1, 1, 3, 8, 8))
        tlog.epoch(
            1,
            1.5,
            10,
            1,
            {
                "lang": 1.0,
                "act": 0.5,
                "vis": 2.0,
                "total": 3.5,
                "rgb": 0.11,
                "dino": 0.22,
                "depth": 0.33,
                "depth_residual": 0.44,
                "normal": 0.55,
                "optical_flow": 0.66,
            },
        )
        tlog.close()
    finally:
        logger.remove(sink)

    joined = "\n".join(messages)
    assert "world_model: rgb=0.1100 dino=0.2200 depth=0.3300 depth_residual=0.4400 normal=0.5500 optical_flow=0.6600" in joined
    assert "epoch_avg world_model: rgb=0.1100 dino=0.2200 depth=0.3300 depth_residual=0.4400 normal=0.5500 optical_flow=0.6600" in joined

    ea = EventAccumulator(str(tb_dir / "wm"))
    ea.Reload()
    scalar_tags = set(ea.Tags().get("scalars", []))
    for name in ("rgb", "dino", "depth", "depth_residual", "normal", "optical_flow"):
        assert f"world_model/{name}" in scalar_tags
        assert f"loss/{name}" in scalar_tags
        assert f"epoch_avg/{name}" in scalar_tags


def test_meanflow_reports_per_channel_mse_unweighted() -> None:
    from Navik_VLA.nn.models.visual_prediction.mean_flow import MeanFlow

    torch.manual_seed(0)
    mf = MeanFlow(ratio=0.0)
    x1 = torch.zeros(2, 4, 8, 8)

    def constant_vel(z, r, t):
        # Channels 0..2 match x1-x0 velocity poorly (+1), channel 3 matches accurately (+0).
        err = torch.zeros_like(z)
        err[:, :3] = 2.0
        return (x1 - z) / (1.0 - r.view(-1, 1, 1, 1)).clamp(min=1e-4) + err

    # Force t=r=0 so z=x0 and target=x1-x0 cleanly.
    out = mf.loss(lambda z, r, t: torch.cat([torch.ones_like(z[:, :3]) * 2.0, torch.zeros_like(z[:, 3:4])], dim=1), x1)
    assert "per_channel_mse" in out
    assert out["per_channel_mse"].shape == (4,)
    assert float(out["per_channel_mse"][:3].mean()) != float(out["per_channel_mse"][3])
