"""Unit tests for StrictYamlLoader."""

from __future__ import annotations

from pathlib import Path

import pytest

from Navik_VLA.core.errors.config_schema_error import ConfigSchemaError
from Navik_VLA.core.nodes.strict_yaml_loader import StrictYamlLoader


def test_load_text_valid_mapping() -> None:
    """Valid YAML mapping parses into a Python dict."""
    text = """
    model:
      name: decoder_transformer
      num_layers: 4
    """
    parsed = StrictYamlLoader.load_text(text, source="valid.yaml")
    assert parsed == {"model": {"name": "decoder_transformer", "num_layers": 4}}


def test_load_file_valid_mapping(tmp_path: Path) -> None:
    """Valid YAML file on disk parses cleanly."""
    cfg_path = tmp_path / "valid.yaml"
    cfg_path.write_text("a: 1\nnested:\n  b: true\n", encoding="utf-8")
    parsed = StrictYamlLoader.load_file(cfg_path)
    assert parsed == {"a": 1, "nested": {"b": True}}


def test_load_text_rejects_duplicate_root_key() -> None:
    """Duplicate keys at the root mapping raise ConfigSchemaError."""
    text = """
    alpha: 1
    beta: 2
    alpha: 3
    """
    with pytest.raises(ConfigSchemaError):
        StrictYamlLoader.load_text(text, source="dup_root.yaml")


def test_load_text_rejects_duplicate_nested_key() -> None:
    """Duplicate keys inside a nested mapping raise ConfigSchemaError."""
    text = """
    outer:
      inner: 1
      other: 2
      inner: 3
    """
    with pytest.raises(ConfigSchemaError):
        StrictYamlLoader.load_text(text, source="dup_nested.yaml")


@pytest.mark.parametrize("text", ["- a\n- b\n", "42\n", '"just a string"\n'])
def test_load_text_rejects_non_mapping_root(text: str) -> None:
    """YAML lists or scalars at the root raise ConfigSchemaError."""
    with pytest.raises(ConfigSchemaError):
        StrictYamlLoader.load_text(text, source="non_mapping.yaml")


def test_load_text_rejects_invalid_yaml_syntax() -> None:
    """Malformed YAML syntax raises ConfigSchemaError."""
    bad_yaml = "key: [unclosed_bracket\n"
    with pytest.raises(ConfigSchemaError):
        StrictYamlLoader.load_text(bad_yaml, source="bad.yaml")


def test_load_file_rejects_duplicate_key(tmp_path: Path) -> None:
    """load_file propagates ConfigSchemaError on duplicate keys."""
    cfg_path = tmp_path / "dup.yaml"
    cfg_path.write_text("x: 1\nx: 2\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        StrictYamlLoader.load_file(cfg_path)
