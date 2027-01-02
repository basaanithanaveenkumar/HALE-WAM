"""Verify MiniCPM5, ByteDance Ouro (LoopLM), and ByteDance Sa2VA LLM registry & config rules."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.core.config.overrides import apply_model_overrides
from Navik_VLA.core.config.run_config import load_vla_config
from Navik_VLA.nn.models.llm_registry import (
    LLAMA_MLP_TARGETS,
    TRUST_REMOTE_CODE_BACKBONES,
    register_hale_wam_llms,
)
from Navik_VLA.nn.models.visual_prediction import VisualDiTPredictor
from Navik_VLA.nn.blocks.heads import FlowActionDecoder
from Navik_VLA.core.prompts.template_registry import resolve_template_name

_CONFIG_ROOT = Path(__file__).resolve().parents[4] / "configs"

_NEW_BACKBONES = {
    "minicpm5-1b": ("openbmb/MiniCPM5-1B", False, "chatml"),
    "minicpm5-2b": ("openbmb/MiniCPM5-2B", False, "chatml"),
    "ouro-1.4b": ("ByteDance/Ouro-1.4B", True, "chatml"),
    "ouro-1.4b-thinking": ("ByteDance/Ouro-1.4B-Thinking", True, "chatml"),
    "ouro-2.6b": ("ByteDance/Ouro-2.6B", True, "chatml"),
    "ouro-2.6b-thinking": ("ByteDance/Ouro-2.6B-Thinking", True, "chatml"),
    "sa2va-1b": ("ByteDance/Sa2VA-1B", True, "qwen"),
    "sa2va-4b": ("ByteDance/Sa2VA-4B", True, "qwen"),
}


@pytest.mark.parametrize("name,expected", list(_NEW_BACKBONES.items()))
def test_new_backbones_registered_with_expected_metadata(name: str, expected: tuple[str, bool, str]) -> None:
    register_hale_wam_llms()
    from hale_core.nn.llm import get_llm_backbone_spec

    repo_id, needs_trust, expected_tpl = expected
    spec = get_llm_backbone_spec(name)
    assert spec.model_id == repo_id
    assert spec.license == "Apache-2.0"
    assert tuple(spec.lora_targets) == LLAMA_MLP_TARGETS
    assert (name in TRUST_REMOTE_CODE_BACKBONES) is needs_trust

    cfg = NavikVLMConfig(llm_backbone=name)
    assert cfg.llm_backbone_config().trust_remote_code is needs_trust
    assert resolve_template_name("auto", llm_backbone=name) == expected_tpl


@pytest.mark.parametrize("tier", ["nimbus", "nimbus_tpv", "nimbus_smolvlm2_256M", "nimbus_qwen35_0_8B", "nano", "pico", "base"])
@pytest.mark.parametrize("stage", ["pretrain", "midtrain"])
def test_tier_stage_configs_exist_and_keep_half_flow_ratio(tier: str, stage: str) -> None:
    path = _CONFIG_ROOT / tier / f"{stage}.yaml"
    assert path.exists(), f"Missing tier config: {path}"
    run = load_vla_config(path)

    # Check the meanflow_visual_predictor vs flow_matching_action_decoder ratio is ~0.50 across tiers.
    cfg = NavikVLMConfig()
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
    ratio = sum(p.numel() for p in flow.parameters()) / sum(p.numel() for p in visual.parameters())
    assert 0.48 <= ratio <= 0.52, f"{path}: flow/meanflow param ratio={ratio:.3f}, expected ~0.50"


def test_ouro_compat_wrappers_adapt_mask_kwargs_and_hidden_states() -> None:
    from types import SimpleNamespace

    from Navik_VLA.nn.models.ouro_backbone import _compute_default_rope_parameters, _wrap_causal_mask_fn, _patch_ouro_module

    # 1. Default RoPE initializer computes standard half-head_dim inverse frequencies.
    cfg = SimpleNamespace(rope_theta=10000.0, partial_rotary_factor=1.0, head_dim=64, hidden_size=128, num_attention_heads=2)
    inv_freq, scale = _compute_default_rope_parameters(cfg)
    assert inv_freq.shape == (32,)
    assert scale == 1.0

    # 2. v5 causal mask wrapper renames input_embeds -> inputs_embeds and drops cache_position.
    def v5_mask(config, inputs_embeds, attention_mask=None, cache=None):
        return (config, inputs_embeds.shape, attention_mask, cache)

    wrapped = _wrap_causal_mask_fn(v5_mask)
    res = wrapped(
        config="cfg",
        input_embeds=torch.zeros(1, 4, 8),
        attention_mask=None,
        past_key_values="kv",
        cache_position=torch.arange(4),
    )
    assert res == ("cfg", (1, 4, 8), None, "kv")

    # 3. _patch_ouro_module populates outputs.hidden_states on 3-tuple OuroModel returns.
    class FakeCore:
        def forward(self, output_hidden_states=False):
            return (SimpleNamespace(last_hidden_state=torch.ones(1, 2, 4), hidden_states=None), [torch.zeros(1, 2, 4)], [])

    fake_model = SimpleNamespace(model=FakeCore())
    _patch_ouro_module(fake_model)
    out, _, _ = fake_model.model.forward(output_hidden_states=True)
    assert out.hidden_states is not None and len(out.hidden_states) == 1

