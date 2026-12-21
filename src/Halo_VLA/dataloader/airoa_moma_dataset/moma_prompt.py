"""AIRoA MoMa chat prompts: tokenizer setup, instruction text, tokenisation and loss masking."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from Halo_VLA.core.config.tokens import get_all_custom_tokens
from Halo_VLA.core.prompts import get_prompt_template


class MomaPromptMixin:
    """AIRoA MoMa chat prompts: tokenizer setup, instruction text, tokenisation and loss masking.

    Mixed into :class:`AiroaMomaDataset`; relies on the attributes its ``__init__`` sets.
    """

    def _setup_tokenizer(self, tokenizer):
        # 1. Use the caller's tokenizer or load the default one.
        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.cfg.tokenizer_name,
                trust_remote_code=True,
            )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 2. Register the VLA's special tokens if they are missing.
        additional_special: List[str] = []
        for tok in get_all_custom_tokens():
            if tok not in self.tokenizer.get_vocab():
                additional_special.append(tok)
        if additional_special:
            self.tokenizer.add_special_tokens(
                {"additional_special_tokens": additional_special}
            )

        from Halo_VLA.core.config.tokens import get_token

        self._image_tok = get_token("image_token")
        self._action_tok = get_token("action_token")
        self._state_tok = get_token("state_token")
        self._world_video_tok = get_token("world_video_token")
        self.pad_token_id = self.tokenizer.pad_token_id

    def _build_text(self, meta: Dict[str, Any], num_images: int) -> Tuple[str, str]:
        """User string (with placeholders) and assistant string."""
        # 1. The task sentence for this episode.
        tasks = meta.get("tasks") or []
        task_txt = tasks[0] if tasks else meta.get("short_horizon_task", "manipulation")
        if not isinstance(task_txt, str):
            task_txt = str(task_txt)

        # 2. User turn: one <image> per frame, then <state>, then the task.
        img_tags = " ".join([self._image_tok] * num_images)
        user_body = (
            f"{img_tags} {self._state_tok} Task: {task_txt}\n"
            "Predict the robot's motion and describe the next step."
        )
        # One <halo_world_video> token per future frame to predict, so the transformer
        # emits exactly num_predict_frames query vectors for the DiT conditioning.
        wv_tokens = self._world_video_tok * self.cfg.num_predict_frames
        assistant_body = (
            f"I will execute the task: {task_txt}\n"
            f"{wv_tokens}{self._action_tok}"
        )
        return user_body, assistant_body

    def _tokenise_turns(self, user_body: str, assistant_body: str):
        from Halo_VLA.core.config import HaloVLMConfig

        model_cfg = HaloVLMConfig()
        tpl = get_prompt_template(self.cfg.prompt_template, llm_backbone=self.cfg.llm_backbone)
        return tpl.encode_supervised(
            self.tokenizer,
            user_body=user_body,
            assistant_body=assistant_body,
            system_prompt=model_cfg.system_prompt,
            max_seq_len=self.cfg.max_seq_len,
        )
