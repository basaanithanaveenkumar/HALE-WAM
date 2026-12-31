"""Error raised when a tensor shape violates a declared PortSpec contract."""

from Halo_VLA.core.errors.node_error import NodeError


class ShapeMismatchError(NodeError):
    """Raised when an actual or inferred tensor shape disagrees with a PortSpec."""
