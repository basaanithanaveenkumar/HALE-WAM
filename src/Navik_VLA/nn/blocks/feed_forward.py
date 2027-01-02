"""The dense feed-forward network of a transformer block."""

from __future__ import annotations

from torch import nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS


@BLOCKS.register_module(name="feed_forward")
class FeedForward(nn.Sequential):
    """``Linear -> GELU -> Linear -> Dropout``.

    A ``Sequential`` subclass so checkpoint keys stay ``ffn.0.*`` and ``ffn.2.*``.

    Args:
        emb_dim: token width.
        hid_dim: hidden width.
        dropout: dropout on the output.
    """

    input_ports = (PortSpec("x", ("B", "S", "D"), "floating"),)
    output_ports = (PortSpec("output", ("B", "S", "D"), "floating"),)

    def __init__(self, emb_dim: int, hid_dim: int, dropout: float = 0.0) -> None:
        super().__init__(nn.Linear(emb_dim, hid_dim), nn.GELU(), nn.Linear(hid_dim, emb_dim), nn.Dropout(dropout))
