"""Name -> decoder positional encoding (``HaloVLMConfig.pos_encoding``)."""

from __future__ import annotations

from hale_core.registry import NamedRegistry

from Halo_VLA.core.exceptions import HaloVLAConfigError

#: name -> class; every class takes keyword arguments and ignores the ones it does not use.
POSITIONAL_ENCODINGS = NamedRegistry("positional encoding")


def build_positional_encoding(name: str, *, emb_dim: int, head_dim: int, max_length: int, theta: float):
    """Build the positional encoding registered as ``name``.

    Raises:
        HaloVLAConfigError: for an unregistered name.
    """
    if name not in POSITIONAL_ENCODINGS:
        raise HaloVLAConfigError(f"unknown pos_encoding {name!r}; expected one of {tuple(POSITIONAL_ENCODINGS)}")
    return POSITIONAL_ENCODINGS.get(name)(emb_dim=emb_dim, head_dim=head_dim, max_length=max_length, theta=theta)
