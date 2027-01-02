"""Tests for muon_aux_adamw parameter classifiers and Muon/Aux AdamW splitting.

1-to-1 mirrored tests for ``src/Navik_VLA/training/optimizers/muon_aux_adamw.py``:
- ``is_pretrained_backbone_parameter``
- ``is_nimbus_parameter`` (including rejecting substring-only matches)
- ``split_muon_parameters_with_finetune``
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from Navik_VLA.training.optimizers.muon_aux_adamw import (
    is_nimbus_parameter,
    is_pretrained_backbone_parameter,
    split_muon_parameters_with_finetune,
)


class _MixedParamModel(nn.Module):
    """Minimal CPU model spanning normal, finetune, excluded-2D, 1D, and frozen params."""

    def __init__(self) -> None:
        super().__init__()
        self.fresh_proj = nn.Linear(4, 4, bias=True)
        self.embed = nn.Embedding(8, 4)
        self.frozen_head = nn.Linear(4, 4, bias=False)
        for param in self.frozen_head.parameters():
            param.requires_grad_(False)

        self.vlm = nn.ModuleDict(
            {
                "proj": nn.Linear(4, 4, bias=True),
                "lm_head": nn.Linear(4, 8, bias=False),
            }
        )
        self.backbone = nn.ModuleDict(
            {
                "language": nn.ModuleDict({"mlp": nn.Linear(4, 4, bias=False)}),
            }
        )
        self.adapter = nn.ModuleDict({"lora_A": nn.Linear(4, 2, bias=False)})


@pytest.mark.parametrize(
    "name",
    [
        "lora_A.weight",
        "backbone.layers.0.lora_B.default.weight",
        "vlm.model.layers.0.q_proj.weight",
        "language.layers.0.mlp.weight",
        "backbone.vlm.proj.weight",
        "wrapper.language.norm.weight",
    ],
)
def test_is_pretrained_backbone_parameter_matches_expected_names(name: str) -> None:
    """Matches lora_, top-level vlm./language., and nested .vlm./.language. segments."""
    assert is_pretrained_backbone_parameter(name) is True


@pytest.mark.parametrize(
    "name",
    [
        "fresh_proj.weight",
        "nimbus_transformer.block.weight",
        "visual_vlm_adapter.weight",
        "my_language_head.weight",
        "decoder.proj.bias",
    ],
)
def test_is_pretrained_backbone_parameter_rejects_non_backbone_names(name: str) -> None:
    """Rejects fresh heads, Nimbus, and non-segment substring matches."""
    assert is_pretrained_backbone_parameter(name) is False


@pytest.mark.parametrize(
    "name",
    [
        "nimbus_transformer.layer.0.weight",
        "nimbus_transformer.norm.bias",
        "model.nimbus_transformer.block.weight",
    ],
)
def test_is_nimbus_parameter_positive(name: str) -> None:
    """Matches top-level and nested nimbus_transformer segments."""
    assert is_nimbus_parameter(name) is True


@pytest.mark.parametrize(
    "name",
    [
        "my_nimbus_transformer.weight",
        "nimbus_adapter.weight",
        "vlm.proj.weight",
        "action_head.weight",
    ],
)
def test_is_nimbus_parameter_negative(name: str) -> None:
    """Rejects substring-only prefix matches such as my_nimbus_transformer.weight."""
    assert is_nimbus_parameter(name) is False


def test_split_muon_parameters_with_finetune_partitions_all_six_buckets() -> None:
    """Partitions trainable params into normal/finetune Muon and Aux AdamW groups."""
    torch.manual_seed(0)
    model = _MixedParamModel()

    (
        muon_normal,
        muon_finetune,
        aux_decay_normal,
        aux_no_decay_normal,
        aux_decay_finetune,
        aux_no_decay_finetune,
    ) = split_muon_parameters_with_finetune(model)

    muon_normal_ids = {id(p) for p in muon_normal}
    muon_ft_ids = {id(p) for p in muon_finetune}
    aux_decay_normal_ids = {id(p) for p in aux_decay_normal}
    aux_no_decay_normal_ids = {id(p) for p in aux_no_decay_normal}
    aux_decay_ft_ids = {id(p) for p in aux_decay_finetune}
    aux_no_decay_ft_ids = {id(p) for p in aux_no_decay_finetune}

    # Normal trainable params
    assert id(model.fresh_proj.weight) in muon_normal_ids
    assert id(model.embed.weight) in aux_decay_normal_ids
    assert id(model.fresh_proj.bias) in aux_no_decay_normal_ids

    # Finetune trainable params (top-level vlm, nested language, lora_A)
    assert id(model.vlm["proj"].weight) in muon_ft_ids
    assert id(model.backbone["language"]["mlp"].weight) in muon_ft_ids
    assert id(model.adapter["lora_A"].weight) in muon_ft_ids
    assert id(model.vlm["lm_head"].weight) in aux_decay_ft_ids
    assert id(model.vlm["proj"].bias) in aux_no_decay_ft_ids

    # Frozen parameters are excluded from every bucket
    all_ids = (
        muon_normal_ids
        | muon_ft_ids
        | aux_decay_normal_ids
        | aux_no_decay_normal_ids
        | aux_decay_ft_ids
        | aux_no_decay_ft_ids
    )
    assert id(model.frozen_head.weight) not in all_ids

    # All buckets are pairwise disjoint
    bucket_sizes = [
        len(muon_normal_ids),
        len(muon_ft_ids),
        len(aux_decay_normal_ids),
        len(aux_no_decay_normal_ids),
        len(aux_decay_ft_ids),
        len(aux_no_decay_ft_ids),
    ]
    assert sum(bucket_sizes) == len(all_ids)


def test_split_muon_parameters_with_finetune_respects_trainable_subset() -> None:
    """Explicit trainable_params filters out omitted parameters even if requires_grad=True."""
    torch.manual_seed(1)
    model = _MixedParamModel()
    subset = [model.vlm["proj"].weight, model.fresh_proj.bias]

    (
        muon_normal,
        muon_finetune,
        aux_decay_normal,
        aux_no_decay_normal,
        aux_decay_finetune,
        aux_no_decay_finetune,
    ) = split_muon_parameters_with_finetune(model, trainable_params=subset)

    assert [id(p) for p in muon_normal] == []
    assert [id(p) for p in muon_finetune] == [id(model.vlm["proj"].weight)]
    assert [id(p) for p in aux_decay_normal] == []
    assert [id(p) for p in aux_no_decay_normal] == [id(model.fresh_proj.bias)]
    assert [id(p) for p in aux_decay_finetune] == []
    assert [id(p) for p in aux_no_decay_finetune] == []
