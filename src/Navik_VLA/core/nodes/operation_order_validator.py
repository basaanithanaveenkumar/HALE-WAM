"""Validator for Section 9.3 block ``operation_order`` and derived ``norm_position``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from Navik_VLA.core.errors.config_schema_error import ConfigSchemaError

_COMPUTE_OPS = frozenset({"self_attn", "cross_attn", "ffn"})
_VALID_OPS = _COMPUTE_OPS | frozenset({"norm"})


class OperationOrderValidator:
    """Validates block ``operation_order`` against declared ops and inputs."""

    @staticmethod
    def _validate_types(
        operation_order: Sequence[str], ops: Mapping[str, Any], block_path: str
    ) -> list[str]:
        """Validate container types, non-emptiness, and allowed op tokens."""
        if isinstance(operation_order, (str, bytes)) or not isinstance(operation_order, Sequence):
            raise ConfigSchemaError(f"{block_path}: 'operation_order' must be a sequence of strings.")
        if not operation_order or not all(isinstance(tok, str) for tok in operation_order):
            raise ConfigSchemaError(f"{block_path}: 'operation_order' must be non-empty strings.")
        if not isinstance(ops, Mapping):
            raise ConfigSchemaError(f"{block_path}: 'ops' must be a mapping.")
        order = list(operation_order)
        unknown = sorted(set(order) - _VALID_OPS)
        if unknown:
            raise ConfigSchemaError(f"{block_path}: unknown operation_order token(s) {unknown}.")
        return order

    @staticmethod
    def _derive_norm_position(order: list[str], block_path: str) -> str:
        """Check strict pre-norm or post-norm alternation and return ``'pre'`` or ``'post'``."""
        if len(order) % 2 != 0:
            raise ConfigSchemaError(
                f"{block_path}: invalid operation_order {order}; must alternate norm and compute ops."
            )
        evens = order[0::2]  # positions 2k
        odds = order[1::2]   # positions 2k + 1
        is_pre = all(tok == "norm" for tok in evens) and all(tok in _COMPUTE_OPS for tok in odds)
        if is_pre:
            return "pre"
        is_post = all(tok in _COMPUTE_OPS for tok in evens) and all(tok == "norm" for tok in odds)
        if is_post:
            return "post"
        raise ConfigSchemaError(
            f"{block_path}: invalid operation_order {order}; must be strictly pre-norm or post-norm."
        )

    def validate(
        self,
        operation_order: Sequence[str],
        ops: Mapping[str, Any],
        inputs: Mapping[str, Any] | None = None,
        block_path: str = "block",
    ) -> str:
        """Validate ``operation_order`` and return the derived ``norm_position``.

        Args:
            operation_order: Ordered sequence of op names executed inside a block.
            ops: Mapping of declared operation specs for the block.
            inputs: Optional mapping of declared block input ports.
            block_path: Dotted path used in error messages.

        Returns:
            Derived normalization placement: ``"pre"`` or ``"post"``.

        Raises:
            ConfigSchemaError: If ``operation_order`` is invalid, contains unused or
                missing ops, or has a ``cross_attn`` <-> ``context`` mismatch.
        """
        order = self._validate_types(operation_order, ops, block_path)
        order_set = set(order)
        ops_set = set(ops.keys())
        missing = sorted(order_set - ops_set)
        if missing:
            raise ConfigSchemaError(f"{block_path}: operation_order missing op(s) {missing}.")
        unused = sorted(ops_set - order_set)
        if unused:
            raise ConfigSchemaError(f"{block_path}: unused op(s) {unused} not in operation_order.")
        if not (order_set & _COMPUTE_OPS):
            raise ConfigSchemaError(f"{block_path}: operation_order requires at least one compute op.")
        norm_position = self._derive_norm_position(order, block_path)
        if inputs is not None:
            has_cross = "cross_attn" in order_set
            has_ctx = "context" in inputs
            if has_cross and not has_ctx:
                raise ConfigSchemaError(f"{block_path}: 'cross_attn' requires 'context' input.")
            if has_ctx and not has_cross:
                raise ConfigSchemaError(f"{block_path}: 'context' input requires 'cross_attn' op.")
        return norm_position
