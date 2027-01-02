"""Unit tests for OperationOrderValidator."""

from __future__ import annotations

import pytest

from Navik_VLA.core.errors.config_schema_error import ConfigSchemaError
from Navik_VLA.core.nodes.operation_order_validator import OperationOrderValidator


def _base_ops(include_cross: bool = False) -> dict[str, dict[str, str]]:
    """Create a minimal ops dict for testing operation_order validation."""
    ops = {
        "norm": {"type": "layer_norm"},
        "self_attn": {"type": "multi_head_attention"},
        "ffn": {"type": "feed_forward"},
    }
    if include_cross:
        ops["cross_attn"] = {"type": "multi_head_attention"}
    return ops


def test_pre_norm_self_attn_ffn() -> None:
    """[norm, self_attn, norm, ffn] derives 'pre'."""
    validator = OperationOrderValidator()
    result = validator.validate(
        operation_order=["norm", "self_attn", "norm", "ffn"],
        ops=_base_ops(),
        inputs={"tokens": {"shape": ["B", "T", "D"], "dtype": "floating"}},
        block_path="blocks.transformer_layer",
    )
    assert result == "pre"


def test_post_norm_self_attn_ffn() -> None:
    """[self_attn, norm, ffn, norm] derives 'post'."""
    validator = OperationOrderValidator()
    result = validator.validate(
        operation_order=["self_attn", "norm", "ffn", "norm"],
        ops=_base_ops(),
        inputs={"tokens": {"shape": ["B", "T", "D"], "dtype": "floating"}},
        block_path="blocks.transformer_layer",
    )
    assert result == "post"


def test_pre_norm_with_cross_attn_and_context() -> None:
    """[norm, self_attn, norm, cross_attn, norm, ffn] with context input derives 'pre'."""
    validator = OperationOrderValidator()
    result = validator.validate(
        operation_order=["norm", "self_attn", "norm", "cross_attn", "norm", "ffn"],
        ops=_base_ops(include_cross=True),
        inputs={
            "tokens": {"shape": ["B", "T", "D"], "dtype": "floating"},
            "context": {"shape": ["B", "C", "D"], "dtype": "floating"},
        },
        block_path="blocks.cross_layer",
    )
    assert result == "pre"


def test_post_norm_with_cross_attn_and_context() -> None:
    """[self_attn, norm, cross_attn, norm, ffn, norm] with context input derives 'post'."""
    validator = OperationOrderValidator()
    result = validator.validate(
        operation_order=["self_attn", "norm", "cross_attn", "norm", "ffn", "norm"],
        ops=_base_ops(include_cross=True),
        inputs={
            "tokens": {"shape": ["B", "T", "D"], "dtype": "floating"},
            "context": {"shape": ["B", "C", "D"], "dtype": "floating"},
        },
        block_path="blocks.cross_layer",
    )
    assert result == "post"


@pytest.mark.parametrize(
    "bad_order",
    [
        ["norm", "self_attn", "norm", "norm", "ffn", "norm"],  # sandwich norm
        ["norm", "self_attn", "ffn", "norm"],  # mixed pre/post
        ["norm", "self_attn", "ffn"],  # missing norm before ffn
    ],
)
def test_invalid_norm_layouts_raise(bad_order: list[str]) -> None:
    """Sandwich norm, mixed pre/post, and missing norm raise ConfigSchemaError."""
    validator = OperationOrderValidator()
    with pytest.raises(ConfigSchemaError):
        validator.validate(
            operation_order=bad_order,
            ops=_base_ops(),
            inputs={"tokens": {"shape": ["B", "T", "D"], "dtype": "floating"}},
            block_path="blocks.bad_layer",
        )


def test_unused_op_in_ops_raises() -> None:
    """Declaring an op in ops that is not referenced in operation_order raises ConfigSchemaError."""
    validator = OperationOrderValidator()
    ops = _base_ops()
    ops["unused_op"] = {"type": "l2_norm"}
    with pytest.raises(ConfigSchemaError):
        validator.validate(
            operation_order=["norm", "self_attn", "norm", "ffn"],
            ops=ops,
            inputs={"tokens": {"shape": ["B", "T", "D"], "dtype": "floating"}},
            block_path="blocks.unused_op_layer",
        )


def test_missing_op_in_ops_raises() -> None:
    """Referencing an op in operation_order that is missing from ops raises ConfigSchemaError."""
    validator = OperationOrderValidator()
    ops = _base_ops()
    del ops["ffn"]
    with pytest.raises(ConfigSchemaError):
        validator.validate(
            operation_order=["norm", "self_attn", "norm", "ffn"],
            ops=ops,
            inputs={"tokens": {"shape": ["B", "T", "D"], "dtype": "floating"}},
            block_path="blocks.missing_op_layer",
        )


def test_cross_attn_without_context_input_raises() -> None:
    """Using cross_attn without a context input raises ConfigSchemaError."""
    validator = OperationOrderValidator()
    with pytest.raises(ConfigSchemaError):
        validator.validate(
            operation_order=["norm", "self_attn", "norm", "cross_attn", "norm", "ffn"],
            ops=_base_ops(include_cross=True),
            inputs={"tokens": {"shape": ["B", "T", "D"], "dtype": "floating"}},
            block_path="blocks.no_context",
        )


def test_context_input_without_cross_attn_raises() -> None:
    """Declaring a context input without cross_attn in operation_order raises ConfigSchemaError."""
    validator = OperationOrderValidator()
    with pytest.raises(ConfigSchemaError):
        validator.validate(
            operation_order=["norm", "self_attn", "norm", "ffn"],
            ops=_base_ops(include_cross=False),
            inputs={
                "tokens": {"shape": ["B", "T", "D"], "dtype": "floating"},
                "context": {"shape": ["B", "C", "D"], "dtype": "floating"},
            },
            block_path="blocks.no_cross_attn",
        )
