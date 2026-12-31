"""Error raised when a config references an unregistered node or component type."""

from Halo_VLA.core.errors.node_error import NodeError


class UnknownTypeError(NodeError):
    """Raised when a component type is not registered or defined in block_defs."""
