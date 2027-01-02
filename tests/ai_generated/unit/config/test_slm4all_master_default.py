"""Verify the master tier uses SLM4ALL-v1 and half-sized action / world-model heads."""

from __future__ import annotations

from pathlib import Path

import pytest

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.core.config.run_config import load_vla_config
from Navik_VLA.nn.models.llm_registry import LLAMA_MLP_TARGETS, register_hale_wam_llms
from Navik_VLA.nn.models.visual_prediction import VisualDiTPredictor
from Navik_VLA.nn.blocks.heads import FlowActionDecoder
from Navik_VLA.core.prompts.template_registry import resolve_template_name

_CONFIG_ROOT = Path(__file__).resolve().parents[4] / "configs"


def test_slm4all_v1_registered_and_uses_chatml() -> None:
    register_hale_wam_llms()
    from hale_core.nn.llm import get_llm_backbone_spec

    spec = get_llm_backbone_spec("slm4all-v1")
    assert spec.model_id == "slm4all/SLM4ALL-v1"
    assert spec.license == "Apache-2.0"
    assert spec.params_b == pytest.approx(0.135)
    assert tuple(spec.lora_targets) == LLAMA_MLP_TARGETS
    cfg = NavikVLMConfig(llm_backbone="slm4all-v1")
    assert cfg.llm_backbone_config().trust_remote_code is False
    assert resolve_template_name("auto", llm_backbone="slm4all-v1") == "chatml"


@pytest.mark.parametrize("stage", ["base", "pretrain", "midtrain"])
def test_master_configs_use_slm4all_and_half_sized_heads(stage: str) -> None:
    path = _CONFIG_ROOT / "nimbus_tpv" / f"{stage}.yaml"
    run = load_vla_config(path)
    assert run.model.llm.choice == "slm4all-v1"
    assert run.model.action.navik_flow.hidden_dim == 576
    assert run.model.action.navik_flow.num_layers == 8
    assert run.model.action.navik_flow.num_heads == 9
    assert run.model.world_model.dit.depth == 6
    assert run.model.world_model.dit.hidden_size == 1024
    assert run.model.world_model.dit.num_heads == 16

    cfg = NavikVLMConfig()
    from Navik_VLA.core.config.overrides import apply_model_overrides

    apply_model_overrides(cfg, run.model_overrides())
    visual = VisualDiTPredictor(cfg, num_predict_frames=cfg.num_visual_predict_frames)
    flow = FlowActionDecoder(
        action_dim_flat=cfg.action_dim * cfg.action_chunk_size,
        obs_dim=cfg.emb_dim,
        hidden_dim=cfg.flow_hidden_dim,
        time_embed_dim=cfg.flow_time_embed_dim,
        chunk_size=cfg.action_chunk_size,
        action_dim=cfg.action_dim,
        num_layers=cfg.flow_num_layers,
        num_heads=cfg.flow_num_heads,
        mlp_ratio=cfg.flow_mlp_ratio,
    )
    flow_params = sum(p.numel() for p in flow.parameters())
    visual_params = sum(p.numel() for p in visual.parameters())
    assert 55_000_000 <= flow_params <= 65_000_000
    assert 115_000_000 <= visual_params <= 130_000_000
    assert 0.48 <= flow_params / visual_params <= 0.52
