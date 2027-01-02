"""LLaMA-Factory style declarative prompt template for training and inference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class PromptTemplate:
    """Role slots and masking rules for a family of chat/instruction backbones.

    Mirrors LLaMA-Factory's ``Template`` abstraction so dataloaders, interactive CLI,
    and epoch visualizers share one formatting & label-masking implementation.
    """

    name: str
    system_slot: str
    user_slot: str
    assistant_slot: str
    assistant_open: str
    stop_words: tuple[str, ...] = ()
    default_system: str = ""
    bos: str = ""
    system_in_first_user: bool = False

    def format_conversation(
        self,
        *,
        system_prompt: str | None = None,
        turns: Sequence[tuple[str, str]],
    ) -> tuple[str, list[tuple[bool, str]]]:
        """Render ``turns`` into ``(full_text, [(is_assistant, chunk_text), ...])``."""
        sys_text = (system_prompt if system_prompt is not None else self.default_system).strip()
        spans: list[tuple[bool, str]] = []
        if self.bos:
            spans.append((False, self.bos))

        folded_system = ""
        if sys_text:
            rendered_sys = self.system_slot.replace("{{content}}", sys_text)
            if self.system_in_first_user:
                folded_system = rendered_sys
            elif rendered_sys:
                spans.append((False, rendered_sys))

        used_first_user = False
        for role, content in turns:
            role_low = role.lower()
            if role_low in ("user", "human"):
                body = content
                if folded_system and not used_first_user:
                    body = f"{folded_system}{body}"
                    used_first_user = True
                spans.append((False, self.user_slot.replace("{{content}}", body)))
            elif role_low in ("assistant", "model", "gpt"):
                spans.append((True, self.assistant_slot.replace("{{content}}", content)))
            else:
                spans.append((False, content))

        return "".join(chunk for _, chunk in spans), spans

    def format_camera_tokens(
        self,
        cameras: Sequence[str],
        frames_per_camera: int,
        image_token: str = "<image>",
    ) -> str:
        """Wrap each camera's ``<image>`` tokens with its robotics boundary markers.

        Example:
            ``cameras=("overhead_cam", "wrist_cam_left"), frames_per_camera=2`` ->
            ``"<overhead_cam_start> <image> <image> <overhead_cam_end> "``
            ``"<wrist_cam_left_start> <image> <image> <wrist_cam_left_end>"``
        """
        from Navik_VLA.core.config.tokens import camera_boundary_tokens

        n_frames = max(1, int(frames_per_camera))
        blocks: list[str] = []
        for cam in cameras:
            start_tok, end_tok = camera_boundary_tokens(cam)
            img_span = " ".join([image_token] * n_frames)
            blocks.append(f"{start_tok} {img_span} {end_tok}")
        return " ".join(blocks)

    def build_generation_prompt(
        self,
        *,
        user_body: str,
        system_prompt: str | None = None,
        assistant_prefix_tokens: str = "",
    ) -> str:
        """Build an open-ended prompt ending at the assistant generation prefix."""
        prefix_text, _ = self.format_conversation(
            system_prompt=system_prompt,
            turns=[("user", user_body)],
        )
        return f"{prefix_text}{self.assistant_open}{assistant_prefix_tokens}"

    def _mask_non_assistant_spans(
        self,
        tokenizer: Any,
        spans: list[tuple[bool, str]],
        labels: torch.Tensor,
        full_text: str,
    ) -> torch.Tensor:
        # Fast exact path when there is a single trailing assistant span.
        assistant_indices = [idx for idx, (is_asst, _) in enumerate(spans) if is_asst]
        if len(assistant_indices) == 1 and assistant_indices[0] == len(spans) - 1:
            prompt_prefix = "".join(text for _, text in spans[:-1]) + self.assistant_open
            prefix_ids = tokenizer(
                prompt_prefix,
                max_length=int(labels.numel()),
                truncation=True,
                add_special_tokens=False,
            )["input_ids"]
            n_mask = min(len(prefix_ids), int(labels.numel()))
            labels[:n_mask] = -100
            return labels

        # Multi-turn fallback: mask each non-assistant character span via cumulative lengths.
        seq_len = int(labels.numel())
        cursor = 0
        for is_asst, chunk in spans:
            if not is_asst:
                start_toks = len(
                    tokenizer(full_text[:cursor], truncation=True, max_length=seq_len, add_special_tokens=False)[
                        "input_ids"
                    ]
                )
                end_toks = len(
                    tokenizer(
                        full_text[: cursor + len(chunk)], truncation=True, max_length=seq_len, add_special_tokens=False
                    )["input_ids"]
                )
                labels[start_toks:end_toks] = -100
            else:
                # Also mask role header (e.g. `<|im_start|>assistant\n`) inside an assistant span.
                open_len = len(self.assistant_open)
                if open_len > 0 and chunk.startswith(self.assistant_open):
                    hdr_start = len(
                        tokenizer(full_text[:cursor], truncation=True, max_length=seq_len, add_special_tokens=False)[
                            "input_ids"
                        ]
                    )
                    hdr_end = len(
                        tokenizer(
                            full_text[: cursor + open_len],
                            truncation=True,
                            max_length=seq_len,
                            add_special_tokens=False,
                        )["input_ids"]
                    )
                    labels[hdr_start:hdr_end] = -100
            cursor += len(chunk)
        return labels

    def encode_turns(
        self,
        tokenizer: Any,
        *,
        turns: Sequence[tuple[str, str]],
        system_prompt: str | None = None,
        max_seq_len: int = 256,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Format, tokenize, and mask non-assistant spans for supervised fine-tuning."""
        full_text, spans = self.format_conversation(system_prompt=system_prompt, turns=turns)
        enc = tokenizer(
            full_text,
            max_length=max_seq_len,
            truncation=True,
            padding=False,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        labels = self._mask_non_assistant_spans(tokenizer, spans, labels, full_text)
        labels[attention_mask == 0] = -100
        return input_ids, attention_mask, labels

    def encode_supervised(
        self,
        tokenizer: Any,
        *,
        user_body: str,
        assistant_body: str,
        system_prompt: str | None = None,
        max_seq_len: int = 256,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-turn convenience wrapper over :meth:`encode_turns`."""
        return self.encode_turns(
            tokenizer,
            turns=[("user", user_body), ("assistant", assistant_body)],
            system_prompt=system_prompt,
            max_seq_len=max_seq_len,
        )
