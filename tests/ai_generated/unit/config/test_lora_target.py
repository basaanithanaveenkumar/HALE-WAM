"""Unit tests for LLaMA-Factory style ``lora_target`` parsing, discovery, and config validation."""

from __future__ import annotations

import pytest
import torch.nn as nn
from pydantic import ValidationError

from Navik_VLA.core.config.sections.model.llm_config import LLMConfig
from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.nn.models.lora_targets import discover_all_linear_modules, resolve_lora_target_modules


class _ToyHybridDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 16)
        self.q_proj = nn.Linear(16, 16)
        self.k_proj = nn.Linear(16, 16)
        self.v_proj = nn.Linear(16, 16)
        self.o_proj = nn.Linear(16, 16)
        self.in_proj = nn.Linear(16, 16)
        self.out_proj = nn.Linear(16, 16)
        self.w1 = nn.Linear(16, 32)
        self.w2 = nn.Linear(32, 16)
        self.w3 = nn.Linear(16, 32)
        self.lm_head = nn.Linear(16, 32)


def test_discover_all_linear_modules_excludes_lm_head_and_finds_every_linear() -> None:
    model = _ToyHybridDecoder()
    found = discover_all_linear_modules(model)
    assert found == ["in_proj", "k_proj", "o_proj", "out_proj", "q_proj", "v_proj", "w1", "w2", "w3"]
    assert "lm_head" not in found


def test_resolve_lora_target_modules_presets_and_strings() -> None:
    model = _ToyHybridDecoder()

    assert resolve_lora_target_modules("all", model=model) == [
        "in_proj",
        "k_proj",
        "o_proj",
        "out_proj",
        "q_proj",
        "v_proj",
        "w1",
        "w2",
        "w3",
    ]
    assert resolve_lora_target_modules("all-linear", model=model) == resolve_lora_target_modules("all", model=model)
    assert resolve_lora_target_modules("q_proj, v_proj") == ["q_proj", "v_proj"]
    assert resolve_lora_target_modules(["q_proj", "o_proj"]) == ["q_proj", "o_proj"]
    assert resolve_lora_target_modules("attention") == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert resolve_lora_target_modules("mlp") == ["gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"]
    assert resolve_lora_target_modules("default", default_targets=["q_proj", "v_proj"]) == ["q_proj", "v_proj"]
    assert resolve_lora_target_modules(None, default_targets=["q_proj"]) == ["q_proj"]


def test_llm_config_accepts_lora_target_all_and_rejects_conflicting_fields() -> None:
    cfg = LLMConfig.model_validate({"choice": "slm4all-v1", "use_lora": True, "lora_target": "all"})
    assert cfg.lora_target == "all"
    assert cfg.model_overrides()["llm_lora_target"] == "all"

    cfg_csv = LLMConfig.model_validate(
        {"choice": "slm4all-v1", "use_lora": True, "lora_target": "q_proj,v_proj"}
    )
    assert cfg_csv.model_overrides()["llm_lora_target"] == "q_proj,v_proj"

    with pytest.raises((NavikVLAConfigError, ValidationError)):
        LLMConfig.model_validate(
            {
                "choice": "slm4all-v1",
                "use_lora": True,
                "lora_target": "all",
                "lora_target_modules": ["q_proj"],
            }
        )

    with pytest.raises((NavikVLAConfigError, ValidationError)):
        LLMConfig.model_validate({"choice": "slm4all-v1", "use_lora": False, "lora_target": "all"})
