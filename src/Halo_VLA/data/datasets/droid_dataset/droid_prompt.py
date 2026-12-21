"""DROID chat prompts: tokenizer setup, instruction text, tokenisation and loss masking."""

from __future__ import annotations

import torch

from Halo_VLA.core.config.tokens import get_all_custom_tokens, get_token
from Halo_VLA.core.prompts import get_prompt_template


class DroidPromptMixin:
    """DROID chat prompts: tokenizer setup, instruction text, tokenisation and loss masking.

    Mixed into :class:`DROIDDataset`; relies on the attributes its ``__init__`` sets.
    """

    def _setup_tokenizer(self, tokenizer) -> None:
        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.cfg.tokenizer_name, trust_remote_code=True,
            )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        extra = [
            tok for tok in get_all_custom_tokens()
            if tok not in self.tokenizer.get_vocab()
        ]
        if extra:
            self.tokenizer.add_special_tokens({"additional_special_tokens": extra})

        self._image_tok = get_token("image_token")
        self._action_tok = get_token("action_token")
        self._state_tok = get_token("state_token")
        self._world_video_tok = get_token("world_video_token")
        self.action_vocab = None
        if getattr(self.cfg, "action_tokens", False):
            from Halo_VLA.data.action_tokens.action_token_vocab import ActionTokenVocab

            self.action_vocab = ActionTokenVocab(self.cfg.action_token_bins)
            self.action_vocab.add_to(self.tokenizer)
        self.pad_token_id = self.tokenizer.pad_token_id

    def _build_text(
        self,
        task: str,
        num_images: int,
        action_text: str = "",
        num_states: int = 1,
        cameras: tuple[str, ...] | None = None,
        prompt_style: str = "droid",
    ) -> tuple[str, str]:
        """
        Build the (user, assistant) string pair for one sample.

        One ``<image>`` token per context frame (camera-tagged when ``cameras`` has >1 views),
        ``num_states`` ``<state>`` tokens, one ``<halo_world_video>`` per future frame,
        one ``<action>`` token, then ``action_text`` (the ground-truth action tokens, when used).
        """
        if cameras and len(cameras) > 1:
            tpl = get_prompt_template(self.cfg.prompt_template, llm_backbone=self.cfg.llm_backbone)
            per_cam = max(1, num_images // len(cameras))
            img_tags = tpl.format_camera_tokens(cameras, per_cam, self._image_tok)
        else:
            img_tags = " ".join([self._image_tok] * num_images)
        state_tags = " ".join([self._state_tok] * max(1, num_states))
        # one query per predicted frame, of every camera
        wv_tokens = self._world_video_tok * self.cfg.num_predict_frames * len(getattr(self.cfg, "cameras", None) or [None])
        if prompt_style == "simulation_bc":
            user_body = (
                f"{img_tags} {state_tags} Task: {task}\n"
                "Predict the future geometry, camera motion, visual rollout, and next action."
            )
            assistant_body = f"Step plan: Execute bimanual trajectory.\n{wv_tokens}{self._action_tok}{action_text}"
            return user_body, assistant_body
        user_body = (
            f"{img_tags} {state_tags} Task: {task}\n"
            "Predict the robot motion and describe the next action."
        )
        assistant_body = (
            f"Executing: {task}\n"
            f"{wv_tokens}{self._action_tok}{action_text}"
        )
        return user_body, assistant_body

    def _tokenise(
        self, user_body: str, assistant_body: str, *, system_prompt: str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from Halo_VLA.core.config import HaloVLMConfig
        model_cfg = HaloVLMConfig()
        tpl = get_prompt_template(self.cfg.prompt_template, llm_backbone=self.cfg.llm_backbone)
        return tpl.encode_supervised(
            self.tokenizer,
            user_body=user_body,
            assistant_body=assistant_body,
            system_prompt=system_prompt if system_prompt is not None else model_cfg.system_prompt,
            max_seq_len=self.cfg.max_seq_len,
        )
