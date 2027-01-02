"""VLA query hidden-state gather block for Section 9.3 sequential models."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS


@BLOCKS.register_module(name="vla_query_gather_block")
class VlaQueryGatherBlock(nn.Module):
    """Gathers action and world-video query hidden states from decoder outputs.

    Args:
        emb_dim: Decoder hidden dimension.
        action_token_id: Placeholder token ID for action query tokens.
        world_video_token_id: Placeholder token ID for world-video query tokens.
    """

    input_ports = (
        PortSpec("tokens", ("B", "T_all", "D"), "floating"),
        PortSpec("input_ids", ("B", "S"), "int64"),
    )
    output_ports = (
        PortSpec("action_hiddens", ("B", "N_act", "D"), "floating", optional=True),
        PortSpec("world_video_query_hiddens", ("B", "N_wv", "D"), "floating", optional=True),
    )

    def __init__(
        self,
        emb_dim: int,
        action_token_id: int = 11,
        world_video_token_id: int = 13,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.action_token_id = action_token_id
        self.world_video_token_id = world_video_token_id

    def _gather(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        num_prepended: int,
    ) -> torch.Tensor | None:
        batch = token_mask.size(0)
        max_found = int(token_mask.sum(dim=1).max().item())
        if max_found == 0:
            return None
        gathered: list[torch.Tensor] = []
        for idx in range(batch):
            positions = token_mask[idx].nonzero(as_tuple=True)[0] + num_prepended   # [n_found]
            hiddens = tokens[idx, positions]                                        # [n_found, D]
            if hiddens.size(0) < max_found:
                pad_rows = max_found - hiddens.size(0)
                pad = tokens.new_zeros((pad_rows, self.emb_dim))                    # [pad_rows, D]
                hiddens = torch.cat([hiddens, pad], dim=0)                          # [max_found, D]
            gathered.append(hiddens)
        return torch.stack(gathered, dim=0)                                         # [B, max_found, D]

    def forward(
        self,
        tokens: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor | None]:
        """Gather action and world-video query hidden states.

        Returns:
            Dictionary with keys ``"action_hiddens"`` and ``"world_video_query_hiddens"``,
            each a tensor of shape ``[B, N, D]`` or ``None`` if absent in ``input_ids``.
        """
        num_prepended = tokens.size(1) - input_ids.size(1)
        action_mask = input_ids == self.action_token_id                             # [B, S]
        wv_mask = input_ids == self.world_video_token_id                            # [B, S]
        action_hiddens = self._gather(tokens, action_mask, num_prepended)           # [B, N_act, D] | None
        wv_hiddens = self._gather(tokens, wv_mask, num_prepended)                   # [B, N_wv, D] | None
        return {
            "action_hiddens": action_hiddens,
            "world_video_query_hiddens": wv_hiddens,
        }
