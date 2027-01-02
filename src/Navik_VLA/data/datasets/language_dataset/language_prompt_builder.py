"""Tokens of a language sample, in plain LLM style."""

from __future__ import annotations

import torch

from Navik_VLA.core.config.tokens import get_all_custom_tokens, get_token
from Navik_VLA.core.exceptions import NavikVLAConfigError

from .language_dataset_config import LanguageDatasetConfig
from .language_window import LanguageWindow


class LanguagePromptBuilder:
    """Builds ``input_ids`` / ``attention_mask`` / ``labels`` for one window.

    The sequence is ordinary text, as in a normal language model::

        <image>  context words  <halo_world_video> x P  dreamed words  <eos>

    * ``<image>`` stands for one blank white picture: there is no real image, and the world
      model needs a first frame to start from.
    * The ``<halo_world_video>`` slots come **after the context and before the dreamed words**.
      The decoder is causal, so the slots see the context but not the answer: the world model
      has to dream the next pictures from the context alone.
    * Labels are the tokens themselves (next-token prediction over the whole text). Only the
      ``<image>`` and slot tokens are left out.

    Args:
        config: dataset settings.
        tokenizer: a ready tokenizer, or ``None`` to load ``config.tokenizer_name``.
    """

    def __init__(self, config: LanguageDatasetConfig, tokenizer=None) -> None:
        self.cfg = config
        self.tokenizer = self._prepare_tokenizer(tokenizer)
        self.pad_token_id = self.tokenizer.pad_token_id
        self.image_token = get_token("image_token")
        self.slots = get_token("world_video_token") * config.num_predict_frames
        self._placeholder_ids = {
            self.tokenizer.convert_tokens_to_ids(get_token("image_token")),
            self.tokenizer.convert_tokens_to_ids(get_token("world_video_token")),
        }

    def prompt(self, context: str) -> str:
        """Everything the model reads before it dreams: the blank frame, the context, the slots."""
        return f"{self.image_token}\n{context}\n{self.slots}"

    def build(self, window: LanguageWindow) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tokenise one window into ``(input_ids, attention_mask, labels)``, each ``[seq_len]``."""
        # 1. The full text: prompt, then the dreamed words, then the end-of-text token.
        text = f"{self.prompt(window.context)}{' '.join(window.dreamed_chunks)}{self.tokenizer.eos_token}"
        ids = self.tokenizer(
            text, max_length=self.cfg.max_seq_len, truncation=True, add_special_tokens=False
        )["input_ids"]
        input_ids = torch.tensor(ids, dtype=torch.long)

        # 2. Cutting the sequence must not lose a slot, or a frame would have no query.
        slot_id = self.tokenizer.convert_tokens_to_ids(get_token("world_video_token"))
        if int((input_ids == slot_id).sum()) != self.cfg.num_predict_frames:
            raise NavikVLAConfigError(
                f"max_seq_len={self.cfg.max_seq_len} cuts the context: raise it or use fewer context chunks"
            )

        # 3. Normal LLM labels: every token is a target, except the picture and slot placeholders.
        labels = input_ids.clone()
        for placeholder in self._placeholder_ids:
            labels[input_ids == placeholder] = -100
        return input_ids, torch.ones_like(input_ids), labels

    def _prepare_tokenizer(self, tokenizer):
        """Load the tokenizer if needed, give it a pad token and the four Navik-VLA special tokens."""
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.cfg.tokenizer_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        missing = [tok for tok in get_all_custom_tokens() if tok not in tokenizer.get_vocab()]
        if missing:
            tokenizer.add_special_tokens({"additional_special_tokens": missing})
        return tokenizer
