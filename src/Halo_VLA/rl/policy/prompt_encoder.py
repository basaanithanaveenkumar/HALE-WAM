"""Tokenises the one prompt of a task, in the training data's chat format."""

from __future__ import annotations

import torch

from Halo_VLA.dataloader.droid_dataset.droid_config import DROIDConfig
from Halo_VLA.dataloader.droid_dataset.droid_prompt import DroidPromptMixin


class PromptEncoder(DroidPromptMixin):
    """One image, one state, the instruction and one action query."""

    def __init__(
        self,
        tokenizer_name: str,
        img_size: int,
        tokenizer=None,
        max_seq_len: int = 512,
        prompt_template: str = "auto",
        llm_backbone: str | None = None,
        num_predict_frames: int = 0,
    ) -> None:
        self.cfg = DROIDConfig(
            data_root="",
            img_size=img_size,
            max_seq_len=max_seq_len,
            num_predict_frames=num_predict_frames,
            tokenizer_name=tokenizer_name,
            prompt_template=prompt_template,
            llm_backbone=llm_backbone,
        )
        self._setup_tokenizer(tokenizer)

    def encode(self, instruction: str, num_images: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        """``instruction`` -> ``input_ids [L]``, ``attention_mask [L]``."""
        input_ids, attention_mask, _ = self._tokenise(*self._build_text(instruction, num_images))
        action_id = self.tokenizer.get_vocab()[self._action_tok]
        if not (input_ids == action_id).any():
            raise ValueError(
                f"Prompt truncated {self._action_tok!r} at max_seq_len={self.cfg.max_seq_len}; "
                "increase max_seq_len or shorten the task instruction."
            )
        return input_ids, attention_mask
