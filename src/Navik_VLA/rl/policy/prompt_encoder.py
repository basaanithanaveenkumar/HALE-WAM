"""Tokenises the one prompt of a task, in the training data's chat format."""

from __future__ import annotations

import torch

from Navik_VLA.data.datasets.droid_dataset.droid_config import DROIDConfig
from Navik_VLA.data.datasets.droid_dataset.droid_prompt import DroidPromptMixin


class PromptEncoder(DroidPromptMixin):
    """Encodes images, states, task text, world-video queries, and action queries."""

    def __init__(
        self,
        tokenizer_name: str,
        img_size: int,
        tokenizer=None,
        max_seq_len: int = 512,
        prompt_template: str = "auto",
        llm_backbone: str | None = None,
        num_predict_frames: int = 0,
        num_world_tokens_per_frame: int = 1,
        num_action_query_tokens: int = 1,
    ) -> None:
        self.cfg = DROIDConfig(
            data_root="",
            img_size=img_size,
            max_seq_len=max_seq_len,
            num_predict_frames=num_predict_frames,
            num_world_tokens_per_frame=max(1, int(num_world_tokens_per_frame)),
            num_action_query_tokens=max(1, int(num_action_query_tokens)),
            tokenizer_name=tokenizer_name,
            prompt_template=prompt_template,
            llm_backbone=llm_backbone,
        )
        self._setup_tokenizer(tokenizer)

    def encode(
        self,
        instruction: str,
        num_images: int = 1,
        num_states: int = 1,
        cameras: tuple[str, ...] | None = None,
        prompt_style: str = "droid",
        system_prompt: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``instruction`` -> ``input_ids [L]``, ``attention_mask [L]``."""
        user_body, assistant_body = self._build_text(
            instruction,
            num_images,
            num_states=num_states,
            cameras=cameras,
            prompt_style=prompt_style,
        )
        input_ids, attention_mask, _ = self._tokenise(
            user_body, assistant_body, system_prompt=system_prompt
        )
        action_id = self.tokenizer.get_vocab()[self._action_tok]
        expected_act = max(1, int(getattr(self.cfg, "num_action_query_tokens", 1)))
        found_act = int((input_ids == action_id).sum().item())
        if found_act != expected_act:
            raise ValueError(
                f"Prompt truncated {self._action_tok!r} at max_seq_len={self.cfg.max_seq_len}: "
                f"expected {expected_act}, found {found_act}; increase max_seq_len or shorten instruction."
            )
        n_cams = len(getattr(self.cfg, "cameras", None) or [None])
        expected_wv = max(0, int(self.cfg.num_predict_frames)) * max(
            1, int(getattr(self.cfg, "num_world_tokens_per_frame", 1))
        ) * n_cams
        if expected_wv > 0:
            wv_id = self.tokenizer.get_vocab()[self._world_video_tok]
            found_wv = int((input_ids == wv_id).sum().item())
            if found_wv != expected_wv:
                raise ValueError(
                    f"Prompt truncated {self._world_video_tok!r} at max_seq_len={self.cfg.max_seq_len}: "
                    f"expected {expected_wv}, found {found_wv}; increase max_seq_len or shorten instruction."
                )
        return input_ids, attention_mask
