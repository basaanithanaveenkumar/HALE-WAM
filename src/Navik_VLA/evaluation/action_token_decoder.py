"""Greedy decoding restricted to the action tokens."""

from __future__ import annotations

import torch

from Navik_VLA.data.action_tokens.action_token_vocab import ActionTokenVocab


class ActionTokenDecoder:
    """Writes ``count`` action tokens after a prompt that ends with ``<halo_action>``.

    Every step takes the most likely **action** token: other tokens are never chosen, so the
    output always decodes to a valid action. Each step reruns the whole sequence (the decoder
    has no key-value cache), so a chunk of ``steps x D`` tokens costs that many forward passes.

    Args:
        model: a ``NavikVLM`` trained with ``action_decoding`` ``tokens`` or ``both``.
        vocab: the action tokens of that model.
    """

    def __init__(self, model: torch.nn.Module, vocab: ActionTokenVocab) -> None:
        self.model, self.vocab = model, vocab

    @torch.no_grad()
    def decode(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        states: torch.Tensor,
        count: int,
        image_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Bins ``[count]`` for a batch of one (``input_ids [1, S]``)."""
        ids, mask, bins = input_ids, attention_mask, []
        for _ in range(count):
            logits = self.model(
                images=images,
                input_ids=ids,
                attention_mask=mask,
                states=states,
                image_mask=image_mask,
            )[0]
            choice = int(logits[0, -1, self.vocab.first_id : self.vocab.end_id].argmax())
            bins.append(choice)
            token = torch.tensor([[self.vocab.first_id + choice]], device=ids.device)
            ids = torch.cat([ids, token], dim=1)
            mask = torch.cat([mask, torch.ones_like(token)], dim=1)
        return torch.tensor(bins)
