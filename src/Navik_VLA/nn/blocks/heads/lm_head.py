"""Linear projection from hidden states to vocabulary logits."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS


@BLOCKS.register_module(name="lm_head")
class LMHead(nn.Module):
    """Vocabulary projection; the input is already normalised by the decoder.

    Args:
        hidden_size: hidden state width.
        vocab_size: vocabulary size.
    """

    input_ports = (PortSpec("final_states", ("B", "S", "D"), "floating"),)
    output_ports = (PortSpec("logits", ("B", "S", "V"), "floating"),)

    def __init__(self, hidden_size: int, vocab_size: int) -> None:
        super().__init__()
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, final_states: torch.Tensor) -> torch.Tensor:
        """``final_states [B, S, D]`` -> logits ``[B, S, vocab]``."""
        return self.lm_head(final_states)  # [B, S, vocab]
