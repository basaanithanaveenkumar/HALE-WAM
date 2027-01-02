"""Deduplicated cache and mixing validator for Section 9.3 positional encodings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from Navik_VLA.core.errors.config_schema_error import ConfigSchemaError
from Navik_VLA.nn.layers.positional.positional_encoding import PositionalEncoding
from Navik_VLA.nn.layers.positional.rotary_positional_encoding import RotaryPositionalEncoding

_RELATIVE_TYPES = frozenset({"rope", "alibi"})
_ABSOLUTE_TYPES = frozenset({"learned", "sinusoidal"})
_ALL_TYPES = _RELATIVE_TYPES | _ABSOLUTE_TYPES


class PositionalEncodingCache:
    """Caches one positional encoding instance per distinct ``(type, theta, head_dim)``."""

    def __init__(self) -> None:
        """Initialize an empty cache of shared positional encoding modules."""
        self._cache: dict[tuple[Any, ...], PositionalEncoding] = {}

    @staticmethod
    def _extract_type(cfg: Mapping[str, Any] | None, label: str) -> str | None:
        """Validate a positional encoding config mapping and return its normalized type."""
        if cfg is None:
            return None
        if not isinstance(cfg, Mapping) or "type" not in cfg:
            raise ConfigSchemaError(f"{label}: positional encoding config must be a mapping with 'type'.")
        pe_type = str(cfg["type"]).lower()
        if pe_type not in _ALL_TYPES:
            raise ConfigSchemaError(
                f"{label}: unknown positional encoding type '{pe_type}'."
            )
        return pe_type

    @staticmethod
    def _build_alibi(head_dim: int) -> PositionalEncoding:
        """Create a lightweight ALiBi ``PositionalEncoding`` with a non-persistent slopes buffer."""
        encoding = PositionalEncoding()
        exponents = torch.arange(1, max(int(head_dim), 1) + 1, dtype=torch.float32)  # [head_dim]
        slopes = 2.0 ** (-8.0 * exponents / max(int(head_dim), 1))  # geometric ALiBi decay
        encoding.register_buffer("slopes", slopes, persistent=False)
        return encoding

    def get_or_create(
        self,
        cfg: Mapping[str, Any] | None,
        head_dim: int,
    ) -> PositionalEncoding | None:
        """Return the shared positional encoding instance for ``(cfg, head_dim)``.

        Builds one table per distinct ``(type, theta, head_dim)`` tuple and returns
        the exact same object instance on repeated calls.

        Args:
            cfg: Positional encoding mapping (e.g. ``{"type": "rope", "theta": 10000.0}``)
                or ``None`` when positional encoding is disabled.
            head_dim: Width of a single attention head.

        Returns:
            Shared ``PositionalEncoding`` instance, or ``None`` if disabled.

        Raises:
            ConfigSchemaError: If ``cfg`` specifies an unknown or invalid encoding type.
        """
        pe_type = self._extract_type(cfg, "positional_encoding")
        if pe_type is None or cfg is None:
            return None
        width = int(head_dim)
        if pe_type == "rope":
            theta = float(cfg.get("theta", 10000.0))
            key: tuple[Any, ...] = ("rope", theta, width)
            if key not in self._cache:
                self._cache[key] = RotaryPositionalEncoding(head_dim=width, theta=theta)
            return self._cache[key]
        if pe_type == "alibi":
            key = ("alibi", width)
            if key not in self._cache:
                self._cache[key] = self._build_alibi(width)
            return self._cache[key]
        raise ConfigSchemaError(f"positional_encoding: unsupported relative type '{pe_type}'.")

    def validate_no_mixing(
        self,
        default_pe: Mapping[str, Any] | None,
        embed_pe: Mapping[str, Any] | None,
        op_pes: Sequence[Mapping[str, Any] | None],
        model_path: str = "model",
    ) -> None:
        """Ensure relative and absolute positional encodings are never mixed in one model.

        Args:
            default_pe: Model-level default positional encoding config.
            embed_pe: Embedding-level positional encoding config, if any.
            op_pes: Per-operation positional encoding configs.
            model_path: Dotted model path used in error messages.

        Raises:
            ConfigSchemaError: If relative and absolute encodings are mixed or an
                invalid encoding type is encountered.
        """
        def_type = self._extract_type(default_pe, f"{model_path}.defaults.positional_encoding")
        emb_type = self._extract_type(embed_pe, f"{model_path}.embed.positional_encoding")
        op_types = [
            self._extract_type(pe, f"{model_path}.ops[{idx}].positional_encoding")
            for idx, pe in enumerate(op_pes)
        ]
        if emb_type in _RELATIVE_TYPES:
            raise ConfigSchemaError(
                f"{model_path}: relative encoding '{emb_type}' is not allowed on embeddings."
            )
        if def_type in _ABSOLUTE_TYPES:
            raise ConfigSchemaError(
                f"{model_path}: absolute encoding '{def_type}' is not allowed in defaults."
            )
        for idx, op_type in enumerate(op_types):
            if op_type in _ABSOLUTE_TYPES:
                raise ConfigSchemaError(
                    f"{model_path}: absolute encoding '{op_type}' is not allowed on op {idx}."
                )
        has_relative = (def_type in _RELATIVE_TYPES) or any(t in _RELATIVE_TYPES for t in op_types)
        has_absolute = emb_type in _ABSOLUTE_TYPES
        if has_relative and has_absolute:
            raise ConfigSchemaError(
                f"{model_path}: cannot mix relative and absolute positional encodings."
            )
