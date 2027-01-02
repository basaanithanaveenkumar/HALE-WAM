"""Image, conversation, action, and state parsing mixin for EODataset."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import torch
from loguru import logger

from Navik_VLA.core.config.tokens import get_token
from Navik_VLA.core.prompts import get_prompt_template

IMAGE_TOKEN = get_token("image_token")
ACTION_TOKEN = get_token("action_token")
STATE_TOKEN = get_token("state_token")
WORLD_VIDEO_TOKEN = get_token("world_video_token")


class EOSampleAssemblerMixin:
    """Decodes EO-Data1.5M images, conversation turns, actions, and proprioceptive states.

    Mixed into :class:`EODataset`; relies on attributes set in ``__init__``.
    """

    def _split_images(self, sample: dict, pair_idx: int) -> tuple[list, list]:
        """Return ``(images shown in this question, surplus future frames to predict)``."""
        raw = sample.get("image")
        if raw is None:
            return [], []
        if not isinstance(raw, (list, tuple)):
            raw = [raw]
        turns = sample.get("conversation", [])
        shown = [str(t.get("value", t.get("content", ""))).count(IMAGE_TOKEN) for t in turns]

        pairs = self._pair_conversations(sample)
        pair = pairs[min(pair_idx, len(pairs) - 1)] if pairs else []
        if not pair:
            return [], []
        first = next(i for i, turn in enumerate(turns) if turn is pair[0])
        start = sum(shown[:first])
        count = sum(shown[first : first + len(pair)])
        own = list(raw[start : start + count])[: self.cfg.max_images]

        predict = self.cfg.num_predict_frames
        surplus = len(raw) - sum(shown)
        future = list(raw[-predict:]) if predict > 0 and surplus >= predict else []
        return own, future

    def _process_images(self, sample: dict) -> torch.Tensor:
        """Decode PIL images, bytes, paths, or arrays into ``[N, 3, H, W]``."""
        from PIL import Image

        raw = sample.get("image")
        if raw is None:
            return torch.zeros(1, 3, self.cfg.img_size, self.cfg.img_size)
        if not isinstance(raw, (list, tuple)):
            raw = [raw]

        imgs: list[torch.Tensor] = []
        for item in raw[: self.cfg.max_images]:
            if isinstance(item, Image.Image):
                img = item.convert("RGB")
            elif isinstance(item, bytes):
                img = Image.open(io.BytesIO(item)).convert("RGB")
            elif isinstance(item, dict) and "bytes" in item:
                img = Image.open(io.BytesIO(item["bytes"])).convert("RGB")
            elif isinstance(item, str):
                img = Image.open(item).convert("RGB")
            else:
                try:
                    img = Image.fromarray(np.uint8(item)).convert("RGB")
                except Exception:
                    logger.warning("Skipping unrecognised image format: {}", type(item))
                    continue
            imgs.append(self.img_transform(img))

        if not imgs:
            return torch.zeros(1, 3, self.cfg.img_size, self.cfg.img_size)
        return torch.stack(imgs, dim=0)

    def _pair_conversations(self, sample: dict) -> list[list[dict]]:
        """Split a multi-turn conversation into individual ``(user, assistant)`` pairs."""
        conversation = sample.get("conversation", [])
        pairs: list[list[dict]] = []
        i = 0
        while i < len(conversation):
            turn = conversation[i]
            role = turn.get("from", turn.get("role", "human")).lower()
            if role in ("human", "user") and i + 1 < len(conversation):
                next_turn = conversation[i + 1]
                next_role = next_turn.get("from", next_turn.get("role", "")).lower()
                if next_role not in ("human", "user"):
                    pairs.append([turn, next_turn])
                    i += 2
                    continue
            i += 1
        return pairs if pairs else [[]]

    def _process_conversation(
        self,
        sample: dict,
        pair_idx: int = 0,
        max_images: int | None = None,
        predicts_frames: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build ``(input_ids, attention_mask, labels)`` for one ``(user, assistant)`` pair."""
        pairs = self._pair_conversations(sample)
        if not pairs or not pairs[0]:
            return self._empty_text()

        pair = pairs[min(pair_idx, len(pairs) - 1)]
        images_left = max_images

        from Navik_VLA.core.config import NavikVLMConfig

        model_cfg = NavikVLMConfig()
        turns: list[tuple[str, str]] = []
        for turn in pair:
            role = turn.get("from", turn.get("role", "human")).lower()
            value = turn.get("value", turn.get("content", ""))
            if images_left is not None:
                value, images_left = self._limit_image_slots(value, images_left)
            value = value.replace("<vla>", "")
            if role not in ("human", "user"):
                value = value.replace("<action>", ACTION_TOKEN)
                if predicts_frames and ACTION_TOKEN in value and WORLD_VIDEO_TOKEN not in value:
                    wv_tokens = WORLD_VIDEO_TOKEN * self.cfg.num_predict_frames
                    value = value.replace(ACTION_TOKEN, f"{wv_tokens}{ACTION_TOKEN}", 1)
                turns.append(("assistant", value))
            else:
                turns.append(("user", value))

        tpl = get_prompt_template(self.cfg.prompt_template, llm_backbone=self.cfg.llm_backbone)
        return tpl.encode_turns(
            self.tokenizer,
            turns=turns,
            system_prompt=model_cfg.system_prompt,
            max_seq_len=self.cfg.max_seq_len,
        )

    @staticmethod
    def _limit_image_slots(text: str, allowed: int) -> tuple[str, int]:
        """Keep the first ``allowed`` image placeholders and drop the rest."""
        pieces = text.split(IMAGE_TOKEN)
        kept = min(len(pieces) - 1, allowed)
        limited = IMAGE_TOKEN.join(pieces[: kept + 1]) + "".join(pieces[kept + 1 :])
        return limited, allowed - kept

    def _empty_text(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return minimal empty tensors when no conversation is present."""
        ids = torch.full((1,), self.cfg.pad_token_id, dtype=torch.long)
        mask = torch.zeros(1, dtype=torch.long)
        labels = torch.full((1,), -100, dtype=torch.long)
        return ids, mask, labels

    def _process_actions(self, sample: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Process robot action chunks into ``(actions [T, D], action_mask [T])``."""
        raw = sample.get("action")
        if raw is None:
            return torch.zeros(0, self.cfg.action_dim), torch.zeros(0, dtype=torch.long)

        arr = self._to_numpy(raw)
        if arr is None or arr.size == 0:
            return torch.zeros(0, self.cfg.action_dim), torch.zeros(0, dtype=torch.long)

        if arr.ndim == 3:
            arr = arr.reshape(-1, arr.shape[-1])
        elif arr.ndim == 1:
            arr = arr.reshape(1, -1)

        dim = min(arr.shape[1], self.cfg.action_dim)
        actions = torch.tensor(arr[:, :dim], dtype=torch.float32)
        action_mask = torch.ones(actions.shape[0], dtype=torch.long)

        pad_flag = sample.get("action_is_pad")
        if pad_flag is not None:
            pad_arr = self._to_numpy(pad_flag)
            if pad_arr is not None:
                for i, is_pad in enumerate(pad_arr.flatten()[: actions.shape[0]]):
                    if is_pad:
                        action_mask[i] = 0
        return actions, action_mask

    def _process_states(self, sample: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Process robot proprioceptive states into ``(states [T, D], state_mask [T])``."""
        raw = sample.get("state")
        if raw is None:
            return torch.zeros(0, self.cfg.state_dim), torch.zeros(0, dtype=torch.long)

        arr = self._to_numpy(raw)
        if arr is None or arr.size == 0:
            return torch.zeros(0, self.cfg.state_dim), torch.zeros(0, dtype=torch.long)

        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim == 3:
            arr = arr.reshape(-1, arr.shape[-1])

        dim = min(arr.shape[1], self.cfg.state_dim)
        states = torch.tensor(arr[:, :dim], dtype=torch.float32)
        state_mask = torch.ones(states.shape[0], dtype=torch.long)
        return states, state_mask

    @staticmethod
    def _to_numpy(raw: Any) -> np.ndarray | None:
        """Convert various action/state representations to float32 numpy arrays."""
        if isinstance(raw, np.ndarray):
            return raw.astype(np.float32)
        if isinstance(raw, torch.Tensor):
            return raw.numpy().astype(np.float32)
        if isinstance(raw, (list, tuple)):
            try:
                return np.array(raw, dtype=np.float32)
            except (ValueError, TypeError):
                return None
        return None
