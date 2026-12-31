"""Error raised when a tensor dtype family violates a declared PortSpec contract."""

from Halo_VLA.core.errors.node_error import NodeError


class DTypeMismatchError(NodeError):
    """Raised when an actual or inferred tensor dtype family disagrees with a PortSpec."""
