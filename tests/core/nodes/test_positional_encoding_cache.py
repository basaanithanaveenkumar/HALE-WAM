"""Unit tests for PositionalEncodingCache."""

from __future__ import annotations

import pytest

from Navik_VLA.core.errors.config_schema_error import ConfigSchemaError
from Navik_VLA.core.nodes.positional_encoding_cache import PositionalEncodingCache


def test_get_or_create_deduplicates_identical_key() -> None:
    """Repeated calls with identical (type, theta, head_dim) return the exact same instance."""
    cache = PositionalEncodingCache()
    cfg = {"type": "rope", "theta": 10000.0}
    pe1 = cache.get_or_create(cfg, head_dim=8)
    pe2 = cache.get_or_create({"type": "rope", "theta": 10000.0}, head_dim=8)
    assert pe1 is not None
    assert pe1 is pe2


def test_get_or_create_distinguishes_theta_and_head_dim() -> None:
    """Different theta or head_dim produces distinct instances."""
    cache = PositionalEncodingCache()
    pe1 = cache.get_or_create({"type": "rope", "theta": 10000.0}, head_dim=8)
    pe_diff_theta = cache.get_or_create({"type": "rope", "theta": 500000.0}, head_dim=8)
    pe_diff_dim = cache.get_or_create({"type": "rope", "theta": 10000.0}, head_dim=16)
    assert pe1 is not pe_diff_theta
    assert pe1 is not pe_diff_dim
    assert pe_diff_theta is not pe_diff_dim


def test_get_or_create_none_returns_none() -> None:
    """Passing None disables positional encoding and returns None."""
    cache = PositionalEncodingCache()
    assert cache.get_or_create(None, head_dim=8) is None


def test_get_or_create_unknown_type_raises() -> None:
    """Unknown positional encoding type raises ConfigSchemaError."""
    cache = PositionalEncodingCache()
    with pytest.raises(ConfigSchemaError):
        cache.get_or_create({"type": "nonexistent_pe"}, head_dim=8)


def test_validate_no_mixing_allows_consistent_configs() -> None:
    """RoPE default with RoPE/None op overrides and learned embed with None default both pass."""
    cache = PositionalEncodingCache()
    cache.validate_no_mixing(
        default_pe={"type": "rope", "theta": 10000.0},
        embed_pe=None,
        op_pes=[{"type": "rope", "theta": 500000.0}, None],
        model_path="models.decoder",
    )
    cache.validate_no_mixing(
        default_pe=None,
        embed_pe={"type": "learned"},
        op_pes=[None],
        model_path="models.encoder",
    )


def test_validate_no_mixing_rejects_rope_plus_learned() -> None:
    """Mixing RoPE default with learned embed_pe raises ConfigSchemaError."""
    cache = PositionalEncodingCache()
    with pytest.raises(ConfigSchemaError):
        cache.validate_no_mixing(
            default_pe={"type": "rope", "theta": 10000.0},
            embed_pe={"type": "learned"},
            op_pes=[None],
            model_path="models.mixed_pe",
        )


def test_validate_no_mixing_rejects_unknown_kind() -> None:
    """Unknown positional encoding kind raises ConfigSchemaError."""
    cache = PositionalEncodingCache()
    with pytest.raises(ConfigSchemaError):
        cache.validate_no_mixing(
            default_pe={"type": "mystery_pe"},
            embed_pe=None,
            op_pes=[],
            model_path="models.unknown_pe",
        )
