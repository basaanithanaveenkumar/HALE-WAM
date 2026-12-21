"""Name -> router lookup (``HaloVLMConfig.moe_router``)."""

from __future__ import annotations

from hale_core.registry import NamedRegistry

from Halo_VLA.core.exceptions import HaloVLAConfigError
from Halo_VLA.nn.layers.moe.router import Router

#: router name -> class with the ``(emb_dim, num_exprts, best_k)`` constructor.
ROUTERS = NamedRegistry("moe router")


def build_router(name: str, emb_dim: int, num_experts: int, best_k: int) -> Router:
    """Build the router registered as ``name``.

    Raises:
        HaloVLAConfigError: for an unregistered name or ``best_k`` outside ``[1, num_experts]``.
    """
    if name not in ROUTERS:
        raise HaloVLAConfigError(f"unknown moe_router {name!r}; expected one of {tuple(ROUTERS)}")
    if not 1 <= best_k <= num_experts:
        raise HaloVLAConfigError(f"moe_top_k={best_k} must be between 1 and the {num_experts} routed experts")
    return ROUTERS.get(name)(emb_dim, num_experts, best_k)
