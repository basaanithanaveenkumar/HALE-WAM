"""VLA multimodal sequence splice block for Section 9.3 sequential models."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS


@BLOCKS.register_module(name="vla_sequence_splice_block")
class VlaSequenceSpliceBlock(nn.Module):
    """Embeds text tokens and splices vision and robot-state embeddings into one sequence.

    Args:
        vocab_size: Token vocabulary size for text embedding lookup.
        emb_dim: Shared decoder hidden dimension.
        max_position_embeddings: Maximum sequence length for positional embeddings.
        state_token_id: Placeholder token ID replaced by ``state_emb``.
        image_token_id: Placeholder token ID marking vision token positions.
    """

    input_ports = (
        PortSpec("vision_tokens", ("B", "P", "D"), "floating"),
        PortSpec("input_ids", ("B", "S"), "int64"),
        PortSpec("attention_mask", ("B", "S"), "int64"),
        PortSpec("state_emb", ("...", "D"), "floating"),
    )
    output_ports = (
        PortSpec("tokens", ("B", "T_all", "D"), "floating"),
        PortSpec("pad_mask", ("B", "T_all"), "bool"),
    )

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int,
        max_position_embeddings: int = 64,
        state_token_id: int = 12,
        image_token_id: int = 10,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, emb_dim)
        self.max_position_embeddings = max_position_embeddings
        self.state_token_id = state_token_id
        self.image_token_id = image_token_id

    def forward(
        self,
        vision_tokens: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        state_emb: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Splice multimodal tokens and build combined padding mask.

        Returns:
            Dictionary with keys ``"tokens"`` (``[B, T_all, D]``) and
            ``"pad_mask"`` (``[B, T_all]`` bool).
        """
        batch = input_ids.size(0)
        text_embeds = self.token_embedding(input_ids).to(vision_tokens.dtype)       # [B, S, D]
        if state_emb.dim() == 2:
            state_tokens = state_emb.unsqueeze(1).to(vision_tokens.dtype)           # [B, 1, D]
        else:
            state_tokens = state_emb.reshape(batch, -1, vision_tokens.size(-1)).to(
                vision_tokens.dtype
            )                                                                       # [B, N_s, D]
        combined = torch.cat([vision_tokens, state_tokens, text_embeds], dim=1)     # [B, T_all, D]
        prefix_len = vision_tokens.size(1) + state_tokens.size(1)
        prefix_mask = torch.ones(
            (batch, prefix_len),
            device=attention_mask.device,
            dtype=torch.bool,
        )                                                                           # [B, P + N_s]
        text_mask = attention_mask.bool()                                           # [B, S]
        pad_mask = torch.cat([prefix_mask, text_mask], dim=1)                       # [B, T_all]
        return {"tokens": combined, "pad_mask": pad_mask}
