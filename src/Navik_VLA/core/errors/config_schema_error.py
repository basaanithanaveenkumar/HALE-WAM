"""Error raised on invalid or malformed configuration schemas."""

from Navik_VLA.core.errors.node_error import NodeError


class ConfigSchemaError(NodeError):
    """Raised when a YAML or dict configuration is invalid or has duplicate keys."""
