"""Unit and parity tests for NodeGraphBuilder and all 11 NodeError subclasses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from Navik_VLA.core.errors.config_schema_error import ConfigSchemaError
from Navik_VLA.core.errors.cycle_error import CycleError
from Navik_VLA.core.errors.dtype_mismatch_error import DTypeMismatchError
from Navik_VLA.core.errors.duplicate_name_error import DuplicateNameError
from Navik_VLA.core.errors.hierarchy_error import HierarchyError
from Navik_VLA.core.errors.missing_input_error import MissingInputError
from Navik_VLA.core.errors.node_error import NodeError
from Navik_VLA.core.errors.output_contract_error import OutputContractError
from Navik_VLA.core.errors.shape_mismatch_error import ShapeMismatchError
from Navik_VLA.core.errors.unexpected_input_error import UnexpectedInputError
from Navik_VLA.core.errors.unknown_reference_error import UnknownReferenceError
from Navik_VLA.core.errors.unknown_type_error import UnknownTypeError
from Navik_VLA.core.nodes.graph_module import GraphModule
from Navik_VLA.core.nodes.node_graph_builder import NodeGraphBuilder
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.ports.port_validator import PortValidator
from Navik_VLA.nn.layers.positional.rotary_positional_encoding import (
    RotaryPositionalEncoding,
)
from Navik_VLA.nn.models.backbones.decoder_transformer import DecoderTransformer

REPO_ROOT = Path(__file__).resolve().parents[3]
DECODER_YAML = REPO_ROOT / "configs" / "models" / "decoder_transformer.yaml"
LOOPED_YAML = REPO_ROOT / "configs" / "models" / "decoder_transformer_looped.yaml"


def _extract_tensor(out: Any) -> torch.Tensor:
    """Extract the primary tensor from a GraphModule dict output or raw Tensor."""
    if isinstance(out, dict):
        return next(iter(out.values()))
    return out


def test_load_and_build_decoder_transformer_yaml() -> None:
    """NodeGraphBuilder loads, validates, and builds configs/models/decoder_transformer.yaml."""
    builder = NodeGraphBuilder()
    resolved = builder.load_and_validate(DECODER_YAML)
    assert "model_name" in resolved
    assert "model_spec" in resolved

    gm = builder.build_model(DECODER_YAML, attach_hooks=True)
    assert isinstance(gm, GraphModule)


def test_load_and_build_decoder_transformer_looped_yaml() -> None:
    """NodeGraphBuilder loads, validates, and runs configs/models/decoder_transformer_looped.yaml."""
    builder = NodeGraphBuilder()
    resolved = builder.load_and_validate(LOOPED_YAML)
    assert "model_name" in resolved

    gm = builder.build_model(LOOPED_YAML, attach_hooks=True)
    gm.eval()
    emb_dim = gm.state_dict()["norm.weight"].shape[0]
    torch.manual_seed(0)
    x = torch.randn(2, 4, emb_dim)
    out = _extract_tensor(gm(x))
    assert out.shape == (2, 4, emb_dim)
    assert torch.isfinite(out).all()


def test_bit_for_bit_parity_with_decoder_transformer() -> None:
    """Built GraphModule matches DecoderTransformer state_dict, forward output (diff==0), and grads."""
    builder = NodeGraphBuilder()
    gm = builder.build_model(DECODER_YAML, attach_hooks=True)
    sd = gm.state_dict()

    emb_dim = sd["norm.weight"].shape[0]
    layer_indices = sorted(
        {int(k.split(".")[1]) for k in sd if k.startswith("layers.")}
    )
    num_layers = len(layer_indices)
    mlp_dim = sd["layers.0.ffn.0.weight"].shape[0]
    num_heads = gm.layers[0].attn.num_heads

    ref = DecoderTransformer(
        num_layers=num_layers,
        emb_dim=emb_dim,
        num_heads=num_heads,
        mlp_dim=mlp_dim,
        drop_fact=0.0,
        use_moe=False,
    )

    assert set(gm.state_dict().keys()) == set(ref.state_dict().keys())
    gm.load_state_dict(ref.state_dict(), strict=True)
    gm.eval()
    ref.eval()

    torch.manual_seed(17)
    x_ref = torch.randn(2, 5, emb_dim, requires_grad=True)
    x_gm = x_ref.detach().clone().requires_grad_(True)
    pos = RotaryPositionalEncoding(head_dim=emb_dim // num_heads, theta=10000.0)

    y_ref = ref(x_ref, positional=pos)
    y_gm = _extract_tensor(gm(x_gm))

    assert (y_gm - y_ref).abs().max().item() == 0.0

    y_ref.sum().backward()
    y_gm.sum().backward()

    assert x_ref.grad is not None and x_gm.grad is not None
    assert torch.allclose(x_gm.grad, x_ref.grad, atol=1e-6)

    ref_params = dict(ref.named_parameters())
    for name, param in gm.named_parameters():
        assert param.grad is not None
        assert ref_params[name].grad is not None
        assert torch.allclose(param.grad, ref_params[name].grad, atol=1e-6)


def test_hook_non_interference_on_built_graph_module() -> None:
    """attach_hooks=True vs attach_hooks=False gives identical outputs, grads, and state_dict keys."""
    builder = NodeGraphBuilder()
    gm_hooked = builder.build_model(DECODER_YAML, attach_hooks=True)
    gm_plain = builder.build_model(DECODER_YAML, attach_hooks=False)

    assert list(gm_hooked.state_dict().keys()) == list(gm_plain.state_dict().keys())
    gm_plain.load_state_dict(gm_hooked.state_dict(), strict=True)
    gm_hooked.eval()
    gm_plain.eval()

    emb_dim = gm_hooked.state_dict()["norm.weight"].shape[0]
    torch.manual_seed(99)
    x1 = torch.randn(2, 4, emb_dim, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y1 = _extract_tensor(gm_hooked(x1))
    y2 = _extract_tensor(gm_plain(x2))
    assert torch.equal(y1, y2)

    y1.sum().backward()
    y2.sum().backward()
    assert x1.grad is not None and x2.grad is not None
    assert torch.equal(x1.grad, x2.grad)


def test_error_01_config_schema_error(tmp_path: Path) -> None:
    """ConfigSchemaError on unresolved <from_code> placeholder."""
    bad_yaml = tmp_path / "placeholder.yaml"
    bad_yaml.write_text(
        """
models:
  bad_model:
    inputs:
      tokens: {shape: [B, T, 16], dtype: floating}
    nodes:
      norm:
        type: layer_norm
        normalized_shape: <from_code>
        inputs: {x: tokens}
    direct_layers: [norm]
    outputs:
      hidden: norm
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigSchemaError) as exc_info:
        NodeGraphBuilder().load_and_validate(bad_yaml)
    assert "bad_model" in str(exc_info.value) or "from_code" in str(exc_info.value)


def test_error_02_unknown_type_error() -> None:
    """UnknownTypeError on unregistered node type."""
    spec = {
        "inputs": {"tokens": {"shape": ["B", "T", 16], "dtype": "floating"}},
        "nodes": {
            "mystery": {"type": "nonexistent_node_type_xyz", "inputs": {"x": "tokens"}},
        },
        "outputs": {"hidden": "mystery"},
    }
    with pytest.raises(UnknownTypeError) as exc_info:
        GraphModule(spec, level="model", node_path="models.unknown_type_model")
    assert "mystery" in str(exc_info.value)


def test_error_03_duplicate_name_error(tmp_path: Path) -> None:
    """DuplicateNameError when a sequential model declares two entries with the same name."""
    dup_yaml = tmp_path / "dup_name.yaml"
    dup_yaml.write_text(
        """
models:
  dup_model:
    inputs:
      tokens: {shape: [B, T, 16], dtype: floating}
    direct_layers: [dup_layer]
    sequence:
      - name: dup_layer
        type: layer_norm
        model_dim: 16
      - name: dup_layer
        type: layer_norm
        model_dim: 16
    outputs:
      hidden: {from: dup_layer.tokens, shape: [B, T, 16], dtype: floating}
""",
        encoding="utf-8",
    )
    with pytest.raises(DuplicateNameError) as exc_info:
        NodeGraphBuilder().load_and_validate(dup_yaml)
    assert "dup_layer" in str(exc_info.value)


def test_error_04_hierarchy_error() -> None:
    """HierarchyError when a bare layer is inside a model without direct_layers."""
    spec = {
        "inputs": {"tokens": {"shape": ["B", "T", 16], "dtype": "floating"}},
        "nodes": {
            "bare_norm": {
                "type": "layer_norm",
                "normalized_shape": 16,
                "inputs": {"x": "tokens"},
            },
        },
        "outputs": {"hidden": "bare_norm"},
    }
    with pytest.raises(HierarchyError) as exc_info:
        GraphModule(spec, level="model", node_path="models.hier_model")
    assert "bare_norm" in str(exc_info.value)


def test_error_05_missing_input_error() -> None:
    """MissingInputError when a required input is omitted in YAML."""
    spec = {
        "inputs": {"tokens": {"shape": ["B", "T", 16], "dtype": "floating"}},
        "nodes": {
            "norm": {
                "type": "layer_norm",
                "normalized_shape": 16,
                "inputs": {},
            },
        },
        "direct_layers": ["norm"],
        "outputs": {"hidden": "norm"},
    }
    with pytest.raises(MissingInputError) as exc_info:
        GraphModule(spec, level="model", node_path="models.missing_in_model")
    assert "norm" in str(exc_info.value)


def test_error_06_unexpected_input_error() -> None:
    """UnexpectedInputError when an undeclared input is passed."""
    spec = {
        "inputs": {"tokens": {"shape": ["B", "T", 16], "dtype": "floating"}},
        "nodes": {
            "norm": {
                "type": "layer_norm",
                "normalized_shape": 16,
                "inputs": {"x": "tokens", "bogus_port": "tokens"},
            },
        },
        "direct_layers": ["norm"],
        "outputs": {"hidden": "norm"},
    }
    with pytest.raises(UnexpectedInputError) as exc_info:
        GraphModule(spec, level="model", node_path="models.unexpected_in_model")
    assert "norm" in str(exc_info.value)


def test_error_07_unknown_reference_error() -> None:
    """UnknownReferenceError when referencing a nonexistent sibling."""
    spec = {
        "inputs": {"tokens": {"shape": ["B", "T", 16], "dtype": "floating"}},
        "nodes": {
            "norm": {
                "type": "layer_norm",
                "model_dim": 16,
                "inputs": {"tokens": "does_not_exist.tokens"},
            },
        },
        "direct_layers": ["norm"],
        "outputs": {
            "hidden": {"from": "norm.tokens", "shape": ["B", "T", 16], "dtype": "floating"},
        },
    }
    with pytest.raises(UnknownReferenceError) as exc_info:
        GraphModule(spec, level="model", node_path="models.unknown_ref_model")
    assert "norm" in str(exc_info.value)


def test_error_08_cycle_error() -> None:
    """CycleError when two sibling nodes depend on each other."""
    spec = {
        "inputs": {"tokens": {"shape": ["B", "T", 16], "dtype": "floating"}},
        "nodes": {
            "n1": {
                "type": "layer_norm",
                "model_dim": 16,
                "inputs": {"tokens": "n2.tokens"},
            },
            "n2": {
                "type": "layer_norm",
                "model_dim": 16,
                "inputs": {"tokens": "n1.tokens"},
            },
        },
        "direct_layers": ["n1", "n2"],
        "outputs": {
            "hidden": {"from": "n2.tokens", "shape": ["B", "T", 16], "dtype": "floating"},
        },
    }
    with pytest.raises(CycleError) as exc_info:
        GraphModule(spec, level="model", node_path="models.cyclic_model")
    assert "cyclic_model" in str(exc_info.value)


def test_error_09_shape_mismatch_error() -> None:
    """ShapeMismatchError when passing a wrong-rank tensor to a hooked module."""
    mod = nn.LayerNorm(16)
    in_ports = (PortSpec(name="x", shape=("B", "T", 16), dtype="floating"),)
    out_ports = (PortSpec(name="y", shape=("B", "T", 16), dtype="floating"),)
    handles = PortValidator.attach_hooks(
        mod, in_ports, out_ports, node_path="models.shape_model.norm"
    )
    try:
        with pytest.raises(ShapeMismatchError) as exc_info:
            mod(torch.randn(2, 16))  # rank 2 instead of 3
        assert "models.shape_model.norm" in str(exc_info.value)
    finally:
        for h in handles:
            h.remove()


def test_error_10_dtype_mismatch_error() -> None:
    """DTypeMismatchError when passing int64 to a floating port."""
    mod = nn.Identity()
    in_ports = (PortSpec(name="x", shape=("B", "T", 16), dtype="floating"),)
    out_ports = (PortSpec(name="y", shape=("B", "T", 16), dtype="floating"),)
    handles = PortValidator.attach_hooks(
        mod, in_ports, out_ports, node_path="models.dtype_model.ident"
    )
    try:
        with pytest.raises(DTypeMismatchError) as exc_info:
            mod(torch.zeros(2, 4, 16, dtype=torch.int64))
        assert "models.dtype_model.ident" in str(exc_info.value)
    finally:
        for h in handles:
            h.remove()


def test_error_11_output_contract_error() -> None:
    """OutputContractError when module returns a dict missing a declared output port key."""

    class _BadReturnModule(nn.Module):
        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"wrong_key": x}

    mod = _BadReturnModule()
    in_ports = (PortSpec(name="x", shape=("B", "T", 16), dtype="floating"),)
    out_ports = (PortSpec(name="expected_key", shape=("B", "T", 16), dtype="floating"),)
    handles = PortValidator.attach_hooks(
        mod, in_ports, out_ports, node_path="models.out_contract_model.bad"
    )
    try:
        with pytest.raises(OutputContractError) as exc_info:
            mod(torch.randn(2, 4, 16))
        assert "models.out_contract_model.bad" in str(exc_info.value)
    finally:
        for h in handles:
            h.remove()


def test_unread_model_output_raises_node_error(tmp_path: Path) -> None:
    """Declaring a model output not read by any loss or metric raises NodeError at load time."""
    unread_yaml = tmp_path / "unread_output.yaml"
    unread_yaml.write_text(
        """
models:
  unread_model:
    inputs:
      tokens: {shape: [B, T, 16], dtype: floating}
    nodes:
      norm:
        type: layer_norm
        normalized_shape: 16
        inputs: {x: tokens}
    direct_layers: [norm]
    outputs:
      hidden: norm
      aux_loss: norm
losses:
  main_loss:
    type: mse
    inputs:
      pred: models.unread_model.hidden
      target: batch.target
""",
        encoding="utf-8",
    )
    with pytest.raises(NodeError):
        NodeGraphBuilder().load_and_validate(unread_yaml)
