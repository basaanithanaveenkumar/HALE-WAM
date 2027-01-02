"""Duplicate-key-rejecting YAML loader for Section 9 node and recipe configs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from Navik_VLA.core.errors.config_schema_error import ConfigSchemaError


class StrictYamlLoader(yaml.SafeLoader):
    """Loads YAML text or files while rejecting duplicate mapping keys and non-mapping roots."""

    def __init__(self, stream: Any, source: str = "<string>") -> None:
        """Initialize the safe YAML loader with an origin label for error reporting."""
        super().__init__(stream)
        self._source = source

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        """Construct a mapping while raising ``ConfigSchemaError`` on any duplicate key."""
        self.flatten_mapping(node)  # expand YAML merge keys before checking duplicates
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)  # decode key node
            if key in mapping:
                raise ConfigSchemaError(f"{self._source}: duplicate YAML key '{key}'.")
            value = self.construct_object(value_node, deep=deep)  # decode value node
            mapping[key] = value
        return mapping

    @classmethod
    def load_text(cls, text: str, source: str = "<string>") -> dict[str, Any]:
        """Parse YAML ``text`` into a mapping, rejecting duplicate keys and non-mapping roots.

        Args:
            text: Raw YAML source string.
            source: Human-readable origin used in error messages (e.g. file path).

        Returns:
            Parsed root mapping dictionary.

        Raises:
            ConfigSchemaError: If duplicate YAML keys exist, YAML syntax is invalid,
                or the parsed root object is not a mapping.
        """
        loader = cls(text, source=source)
        try:
            data = loader.get_single_data()  # parse single YAML document
        except yaml.YAMLError as exc:
            raise ConfigSchemaError(f"{source}: invalid YAML syntax: {exc}") from exc
        finally:
            loader.dispose()
        if not isinstance(data, dict):
            kind = type(data).__name__
            raise ConfigSchemaError(f"{source}: root YAML document must be a mapping, got {kind}.")
        return data

    @classmethod
    def load_file(cls, path: str | Path) -> dict[str, Any]:
        """Read and strictly parse a YAML file from disk.

        Args:
            path: Filesystem path to the YAML file.

        Returns:
            Parsed root mapping dictionary.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            ConfigSchemaError: If the file cannot be parsed strictly as a YAML mapping.
        """
        file_path = Path(path)
        text = file_path.read_text(encoding="utf-8")  # raises FileNotFoundError if missing
        return cls.load_text(text, source=str(file_path))
