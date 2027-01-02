"""Turn a window into the batch entry the trainer expects."""

from __future__ import annotations

from typing import Any

import torch

from Navik_VLA.data.datasets.eo_dataset import build_image_transform

from .language_dataset_config import LanguageDatasetConfig
from .language_prompt_builder import LanguagePromptBuilder
from .language_window import LanguageWindow
from .text_frame_renderer import TextFrameRenderer


class LanguageSampleBuilder:
    """Shared by the map-style and the streaming dataset, so both give identical samples.

    Args:
        config: dataset settings.
        tokenizer: a ready tokenizer, or ``None`` to load ``config.tokenizer_name``.
    """

    def __init__(self, config: LanguageDatasetConfig, tokenizer=None) -> None:
        self.cfg = config
        self.prompts = LanguagePromptBuilder(config, tokenizer)
        self.tokenizer = self.prompts.tokenizer
        self.renderer = TextFrameRenderer(config.img_size, config.font_size, config.margin)
        self.img_transform = build_image_transform(config.img_size, config.img_mean, config.img_std)

    def blank_frame(self) -> torch.Tensor:
        """The white picture ``[3, H, W]`` that stands for "no image"."""
        return self.img_transform(self.renderer.render(""))

    def build(self, window: LanguageWindow) -> dict[str, Any]:
        """One sample: a blank input frame, the dreamed pictures, and the text tokens."""
        # 1. Input picture: blank white. Target pictures: each dreamed chunk typed on white.
        images = self.blank_frame().unsqueeze(0)  # [1, 3, H, W]
        future_frames = torch.stack(
            [self.img_transform(self.renderer.render(chunk)) for chunk in window.dreamed_chunks]
        )  # [p, 3, H, W]

        # 2. Text tokens.
        input_ids, attention_mask, labels = self.prompts.build(window)

        return {
            "images": images,                      # [1, 3, H, W]
            "future_frames": future_frames,        # [p, 3, H, W]
            "input_ids": input_ids,                # [seq_len]
            "attention_mask": attention_mask,      # [seq_len]
            "labels": labels,                      # [seq_len]
            "actions": torch.zeros(0, 1),          # no actions: the flow head is skipped
            "action_mask": torch.zeros(0, dtype=torch.long),
            "states": torch.zeros(1, 1),           # unused: there is no <state> token
            "state_mask": torch.zeros(1, dtype=torch.long),
            "num_images": 1,
            "pad_token_id": self.prompts.pad_token_id,
        }
