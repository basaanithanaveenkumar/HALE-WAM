"""Step 1 of MoT: decide which expert owns every token."""

from __future__ import annotations

import torch

#: expert names; a token's expert is its index here
EXPERTS = ("context", "world", "action")


class ExpertAssignment:
    """Maps token ids to experts.

    * ``world``: the ``<halo_world_video>`` queries, whose states condition the frame predictor.
    * ``action``: the ``<halo_action>`` query, whose state conditions the action head.
    * ``context``: everything else, that is image patches, the state and all text.

    Args:
        world_video_token_id: id of ``<halo_world_video>``.
        action_token_id: id of ``<halo_action>``.
    """

    def __init__(self, world_video_token_id: int, action_token_id: int) -> None:
        self.world_video_token_id = world_video_token_id
        self.action_token_id = action_token_id

    def __call__(self, token_ids: torch.Tensor) -> torch.Tensor:
        """``token_ids [B, S]`` -> expert index of every token ``[B, S]``."""
        # 1. Start with everything in the context expert.
        experts = torch.full_like(token_ids, EXPERTS.index("context"))  # [B, S]
        # 2. Hand the frame queries to the world expert.
        experts[token_ids == self.world_video_token_id] = EXPERTS.index("world")
        # 3. Hand the action query to the action expert.
        experts[token_ids == self.action_token_id] = EXPERTS.index("action")
        return experts
