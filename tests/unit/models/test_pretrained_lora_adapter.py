"""Unit tests for PretrainedLoRAAdapter, WarmStartLoader .base. remapping, and stage configs."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from Halo_VLA.config.run_config import load_vla_config
from Halo_VLA.models.halo_vla.lora_linear import LoRALinear
from Halo_VLA.models.halo_vla.pretrained_lora_adapter import PretrainedLoRAAdapter
from Halo_VLA.utils.warm_start_loader import WarmStartLoader


class _DummyPretrainedVLA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.spatial_lifter = nn.Sequential(nn.Linear(8, 8))
        self.state_encoder = nn.Sequential(nn.Linear(8, 8), nn.SiLU(), nn.Linear(8, 8))
        self.flow_matching_action_decoder = nn.MultiheadAttention(8, 2, batch_first=True)
        self.meanflow_visual_predictor = nn.Sequential(nn.Linear(8, 8))


def test_pretrained_lora_adapter_freezes_base_and_preserves_initial_output() -> None:
    model = _DummyPretrainedVLA()
    x = torch.randn(2, 4, 8)
    with torch.no_grad():
        before = model.state_encoder(x)

    wrapped = PretrainedLoRAAdapter.apply(model, r=4, alpha=8, dropout=0.0)
    assert wrapped == 4  # 1 in spatial_lifter + 2 in state_encoder + 1 in meanflow (MHA.out_proj skipped)
    assert isinstance(model.state_encoder[0], LoRALinear)

    with torch.no_grad():
        after = model.state_encoder(x)
    assert torch.allclose(before, after, atol=1e-6)

    for name, param in model.state_encoder.named_parameters():
        if "lora_" in name:
            assert param.requires_grad is True
        else:
            assert param.requires_grad is False


def test_warm_start_loader_maps_full_weights_into_lora_base() -> None:
    src = _DummyPretrainedVLA()
    dst = _DummyPretrainedVLA()
    PretrainedLoRAAdapter.apply(dst, r=4, alpha=8, dropout=0.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = Path(tmpdir) / "pretrain.pt"
        torch.save({"model": src.state_dict()}, ckpt)
        report = WarmStartLoader.load(dst, ckpt)
        assert report.loaded > 0
        assert report.unexpected == 0
        assert torch.allclose(
            src.state_encoder[0].weight, dst.state_encoder[0].base.weight
        )


def test_master_configs_full_pretrain_and_lora_midtrain_with_after_training_viz() -> None:
    pre = load_vla_config("configs/master/pretrain.yaml")
    assert pre.model.llm.use_lora is False
    assert pre.model.llm.freeze_llm is False
    assert pre.model.pretrained_lora is False
    assert pre.viz.every_epoch is False and pre.viz.after_training is True

    mid = load_vla_config("configs/master/midtrain.yaml")
    assert mid.model.llm.use_lora is True
    assert mid.model.llm.freeze_llm is True
    assert mid.model.pretrained_lora is True
    assert mid.viz.every_epoch is False and mid.viz.after_training is True
