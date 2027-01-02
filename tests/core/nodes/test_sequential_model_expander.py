"""Tests for SequentialModelExpander defaults, inheritance, stack/loop, and errors."""
from __future__ import annotations

import pytest
import torch.nn as nn
from torch import Tensor

from Navik_VLA.core.errors import ConfigSchemaError, CycleError
from Navik_VLA.core.nodes.sequential_model_expander import SequentialModelExpander
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS


@BLOCKS.register_module(name="_t2_sme_block")
class _ToySeqBlock(nn.Module):
    input_ports = (PortSpec(name="x", shape=("B", 4), dtype="floating"),)
    output_ports = (PortSpec(name="y", shape=("B", 4), dtype="floating"),)

    def __init__(self, dim: int = 4) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        return x


def test_is_sequential_model() -> None:
    """is_sequential_model distinguishes Section 9.3 specs from plain graph specs."""
    assert SequentialModelExpander.is_sequential_model({"models": {"m": {}}}) is True
    assert SequentialModelExpander.is_sequential_model({"nodes": {}, "outputs": {}}) is False


def test_expand_defaults_blocks_and_sequence() -> None:
    """Expands defaults, block base/overrides, and sequence with stack and loop."""
    raw_spec = {
        "defaults": {"dim": 4},
        "blocks": {
            "base_blk": {
                "inputs": {"x": {"shape": ["B", "${dim}"], "dtype": "floating"}},
                "nodes": {
                    "core": {
                        "type": "_t2_sme_block",
                        "dim": "${dim}",
                        "inputs": {"x": "x"},
                    }
                },
                "outputs": {
                    "y": {
                        "from": "core.y",
                        "shape": ["B", "${dim}"],
                        "dtype": "floating",
                    }
                },
            },
            "derived_blk": {
                "base": "base_blk",
                "overrides": {"nodes.core.dim": 4},
            },
        },
        "models": {
            "tiny_seq": {
                "inputs": {"x": {"shape": ["B", "${dim}"], "dtype": "floating"}},
                "sequence": [
                    {"name": "enc", "type": "derived_blk", "stack": 2},
                    {"name": "refiner", "type": "base_blk", "loop": 3},
                ],
                "outputs": {
                    "y": {
                        "from": "refiner.y",
                        "shape": ["B", "${dim}"],
                        "dtype": "floating",
                    }
                },
            }
        },
    }

    expander = SequentialModelExpander()
    model_name, graph_spec, block_defs = expander.expand(raw_spec)

    assert model_name == "tiny_seq"
    assert "base_blk" in block_defs
    assert "derived_blk" in block_defs
    assert graph_spec["nodes"]["enc"]["stack"] == 2
    assert graph_spec["nodes"]["refiner"]["loop"] == 3
    assert graph_spec["nodes"]["refiner"]["inputs"]["x"] == "enc.y"


def test_rejects_bare_repeat_and_mixed_stack_loop() -> None:
    """Bare repeat and combined stack+loop raise ConfigSchemaError."""
    bare_repeat = {
        "models": {
            "m": {
                "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
                "sequence": [{"name": "a", "type": "_t2_sme_block", "repeat": 2}],
                "outputs": {
                    "y": {"from": "a.y", "shape": ["B", 4], "dtype": "floating"}
                },
            }
        }
    }
    with pytest.raises(ConfigSchemaError):
        SequentialModelExpander().expand(bare_repeat)

    mixed = {
        "models": {
            "m": {
                "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
                "sequence": [
                    {"name": "a", "type": "_t2_sme_block", "stack": 2, "loop": 2}
                ],
                "outputs": {
                    "y": {"from": "a.y", "shape": ["B", 4], "dtype": "floating"}
                },
            }
        }
    }
    with pytest.raises(ConfigSchemaError):
        SequentialModelExpander().expand(mixed)


def test_rejects_block_inheritance_cycle() -> None:
    """Cyclic base references in blocks raise CycleError."""
    cyclic_blocks = {
        "blocks": {
            "blk_a": {"base": "blk_b"},
            "blk_b": {"base": "blk_a"},
        },
        "models": {
            "m": {
                "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
                "sequence": [{"name": "a", "type": "blk_a"}],
                "outputs": {
                    "y": {"from": "a.y", "shape": ["B", 4], "dtype": "floating"}
                },
            }
        },
    }
    with pytest.raises(CycleError):
        SequentialModelExpander().expand(cyclic_blocks)
