"""Tests for GraphValidator static hierarchy, wiring, cycle, and repeat checks."""
from __future__ import annotations

import pytest
import torch.nn as nn
from torch import Tensor

from Navik_VLA.core.errors import (
    ConfigSchemaError,
    CycleError,
    DTypeMismatchError,
    HierarchyError,
    MissingInputError,
    OutputContractError,
    ShapeMismatchError,
    UnexpectedInputError,
    UnknownReferenceError,
    UnknownTypeError,
)
from Navik_VLA.core.nodes.graph_validator import GraphValidator
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS, LAYERS, MODELS


@LAYERS.register_module(name="_t2_gv_layer_float")
class _ToyFloatLayer(nn.Module):
    input_ports = (PortSpec(name="x", shape=("B", 4), dtype="floating"),)
    output_ports = (PortSpec(name="y", shape=("B", 4), dtype="floating"),)

    def forward(self, x: Tensor) -> Tensor:
        return x


@LAYERS.register_module(name="_t2_gv_layer_int")
class _ToyIntLayer(nn.Module):
    input_ports = (PortSpec(name="x", shape=("B", 4), dtype="int64"),)
    output_ports = (PortSpec(name="y", shape=("B", 4), dtype="int64"),)

    def forward(self, x: Tensor) -> Tensor:
        return x


@LAYERS.register_module(name="_t2_gv_layer_dim8")
class _ToyDim8Layer(nn.Module):
    input_ports = (PortSpec(name="x", shape=("B", 8), dtype="floating"),)
    output_ports = (PortSpec(name="y", shape=("B", 8), dtype="floating"),)

    def forward(self, x: Tensor) -> Tensor:
        return x


@BLOCKS.register_module(name="_t2_gv_block_float")
class _ToyFloatBlock(nn.Module):
    input_ports = (PortSpec(name="x", shape=("B", 4), dtype="floating"),)
    output_ports = (PortSpec(name="y", shape=("B", 4), dtype="floating"),)

    def forward(self, x: Tensor) -> Tensor:
        return x


@MODELS.register_module(name="_t2_gv_model_float")
class _ToyFloatModel(nn.Module):
    input_ports = (PortSpec(name="x", shape=("B", 4), dtype="floating"),)
    output_ports = (PortSpec(name="y", shape=("B", 4), dtype="floating"),)

    def forward(self, x: Tensor) -> Tensor:
        return x


def _valid_model_spec() -> dict:
    return {
        "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
        "nodes": {
            "second": {
                "type": "_t2_gv_block_float",
                "inputs": {"x": "first.y"},
            },
            "first": {
                "type": "_t2_gv_block_float",
                "inputs": {"x": "x"},
            },
        },
        "outputs": {
            "y": {"from": "second.y", "shape": ["B", 4], "dtype": "floating"}
        },
    }


def test_topological_ordering() -> None:
    """GraphValidator returns children in topological execution order."""
    order = GraphValidator().validate(_valid_model_spec(), level="model", node_path="m")
    assert order == ["first", "second"]


def test_hierarchy_rules() -> None:
    """Enforces bare-layer direct_layers rule, block-in-model, and no model-in-block."""
    bare_layer_spec = {
        "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
        "nodes": {
            "lay": {"type": "_t2_gv_layer_float", "inputs": {"x": "x"}},
        },
        "outputs": {"y": {"from": "lay.y", "shape": ["B", 4], "dtype": "floating"}},
    }
    with pytest.raises(HierarchyError):
        GraphValidator().validate(bare_layer_spec, level="model", node_path="m")

    # Allowed when listed in direct_layers
    bare_layer_spec["direct_layers"] = ["lay"]
    assert GraphValidator().validate(bare_layer_spec, level="model", node_path="m") == [
        "lay"
    ]

    # Block containing a model raises HierarchyError
    block_with_model = {
        "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
        "nodes": {
            "sub": {"type": "_t2_gv_model_float", "inputs": {"x": "x"}},
        },
        "outputs": {"y": {"from": "sub.y", "shape": ["B", 4], "dtype": "floating"}},
    }
    with pytest.raises(HierarchyError):
        GraphValidator().validate(block_with_model, level="block", node_path="b")

    # Layer containing any child raises HierarchyError
    layer_with_child = {
        "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
        "nodes": {
            "sub": {"type": "_t2_gv_layer_float", "inputs": {"x": "x"}},
        },
        "outputs": {"y": {"from": "sub.y", "shape": ["B", 4], "dtype": "floating"}},
    }
    with pytest.raises(HierarchyError):
        GraphValidator().validate(layer_with_child, level="layer", node_path="l")


def test_unknown_type_and_cycle_errors() -> None:
    """Raises UnknownTypeError for unregistered types and CycleError for cycles."""
    bad_type = {
        "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
        "nodes": {"a": {"type": "nonexistent_t2_type", "inputs": {"x": "x"}}},
        "outputs": {"y": {"from": "a.y", "shape": ["B", 4], "dtype": "floating"}},
    }
    with pytest.raises(UnknownTypeError):
        GraphValidator().validate(bad_type, level="model", node_path="m")

    cyclic = {
        "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
        "nodes": {
            "a": {"type": "_t2_gv_block_float", "inputs": {"x": "b.y"}},
            "b": {"type": "_t2_gv_block_float", "inputs": {"x": "a.y"}},
        },
        "outputs": {"y": {"from": "b.y", "shape": ["B", 4], "dtype": "floating"}},
    }
    with pytest.raises(CycleError):
        GraphValidator().validate(cyclic, level="model", node_path="m")


def test_wiring_and_port_compatibility_errors() -> None:
    """Checks MissingInput, UnexpectedInput, UnknownReference, Shape, DType, OutputContract."""
    missing_in = {
        "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
        "nodes": {"a": {"type": "_t2_gv_block_float", "inputs": {}}},
        "outputs": {"y": {"from": "a.y", "shape": ["B", 4], "dtype": "floating"}},
    }
    with pytest.raises(MissingInputError):
        GraphValidator().validate(missing_in, level="model", node_path="m")

    unexpected_in = {
        "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
        "nodes": {
            "a": {
                "type": "_t2_gv_block_float",
                "inputs": {"x": "x", "extra": "x"},
            }
        },
        "outputs": {"y": {"from": "a.y", "shape": ["B", 4], "dtype": "floating"}},
    }
    with pytest.raises(UnexpectedInputError):
        GraphValidator().validate(unexpected_in, level="model", node_path="m")

    unknown_ref = {
        "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
        "nodes": {
            "a": {"type": "_t2_gv_block_float", "inputs": {"x": "missing"}}
        },
        "outputs": {"y": {"from": "a.y", "shape": ["B", 4], "dtype": "floating"}},
    }
    with pytest.raises(UnknownReferenceError):
        GraphValidator().validate(unknown_ref, level="model", node_path="m")

    shape_mismatch = {
        "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
        "nodes": {
            "a": {"type": "_t2_gv_layer_dim8", "inputs": {"x": "x"}},
        },
        "outputs": {"y": {"from": "a.y", "shape": ["B", 8], "dtype": "floating"}},
    }
    with pytest.raises(ShapeMismatchError):
        GraphValidator().validate(shape_mismatch, level="block", node_path="b")

    dtype_mismatch = {
        "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
        "nodes": {
            "a": {"type": "_t2_gv_layer_int", "inputs": {"x": "x"}},
        },
        "outputs": {"y": {"from": "a.y", "shape": ["B", 4], "dtype": "int64"}},
    }
    with pytest.raises(DTypeMismatchError):
        GraphValidator().validate(dtype_mismatch, level="block", node_path="b")

    bad_output = {
        "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
        "nodes": {"a": {"type": "_t2_gv_block_float", "inputs": {"x": "x"}}},
        "outputs": {},
    }
    with pytest.raises(OutputContractError):
        GraphValidator().validate(bad_output, level="model", node_path="m")


def test_repeat_and_collect_config_schema_errors() -> None:
    """Rejects both stack+loop and invalid collect with ConfigSchemaError."""
    both_stack_loop = {
        "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
        "nodes": {
            "a": {
                "type": "_t2_gv_block_float",
                "stack": 2,
                "loop": 2,
                "inputs": {"x": "x"},
            }
        },
        "outputs": {"y": {"from": "a.y", "shape": ["B", 4], "dtype": "floating"}},
    }
    with pytest.raises(ConfigSchemaError):
        GraphValidator().validate(both_stack_loop, level="model", node_path="m")

    bad_collect = {
        "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
        "nodes": {
            "a": {
                "type": "_t2_gv_block_float",
                "collect": "invalid_mode",
                "inputs": {"x": "x"},
            }
        },
        "outputs": {"y": {"from": "a.y", "shape": ["B", 4], "dtype": "floating"}},
    }
    with pytest.raises(ConfigSchemaError):
        GraphValidator().validate(bad_collect, level="model", node_path="m")
