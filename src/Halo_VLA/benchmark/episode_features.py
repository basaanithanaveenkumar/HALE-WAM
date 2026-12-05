"""What a frozen model computed for every moment: the input of a replacement action head."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch


@dataclass
class EpisodeFeatures:
    """One row per moment, all on one device.

    Attributes:
        memory: decoder states of the image tokens, ``[N, P, D]``.
        words: decoder states of the text tokens, ``[N, L, D]``; zero where padded.
        word_mask: ``[N, L]``, True for real tokens.
        state: robot state, ``[N, S]``.
        action_hiddens: decoder state at ``<halo_action>``, ``[N, n, D]``.
        actions: recorded chunk, ``[N, T, A]``.
        action_mask: ``[N, T]``, True for real steps.
    """

    memory: torch.Tensor
    words: torch.Tensor
    word_mask: torch.Tensor
    state: torch.Tensor
    action_hiddens: torch.Tensor
    actions: torch.Tensor
    action_mask: torch.Tensor

    def __len__(self) -> int:
        return self.actions.size(0)

    def select(self, indices: torch.Tensor) -> dict[str, torch.Tensor]:
        """The rows ``indices`` as a batch dict."""
        return {f.name: getattr(self, f.name)[indices] for f in fields(self)}
