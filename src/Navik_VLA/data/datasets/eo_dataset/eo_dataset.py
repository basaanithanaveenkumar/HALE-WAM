"""EO Dataset."""

from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger
from torch.utils.data import Dataset

from Navik_VLA.core.config.tokens import get_all_custom_tokens

from .eo_dataset_config import EODatasetConfig
from .eo_sample_assembler import (
    ACTION_TOKEN,
    IMAGE_TOKEN,
    STATE_TOKEN,
    WORLD_VIDEO_TOKEN,
    EOSampleAssemblerMixin,
)

__all__ = [
    "ACTION_TOKEN",
    "EODataset",
    "IMAGE_TOKEN",
    "STATE_TOKEN",
    "WORLD_VIDEO_TOKEN",
    "build_image_transform",
]


def build_image_transform(img_size: int, mean: tuple, std: tuple):
    """Build torchvision transforms for images."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class EODataset(EOSampleAssemblerMixin, Dataset):
    """PyTorch Dataset for IPEC-COMMUNITY/EO-Data1.5M.

    Each ``__getitem__`` returns a dict with keys: ``images``, ``input_ids``,
    ``attention_mask``, ``labels``, ``actions``, ``action_mask``, ``states``,
    ``state_mask``, ``num_images``, ``pad_token_id``, and optional ``future_frames``.
    """

    def __init__(
        self,
        config: EODatasetConfig | None = None,
        hf_dataset=None,
        tokenizer=None,
        **kwargs,
    ):
        super().__init__()
        self.cfg = config or EODatasetConfig(**kwargs)
        self._setup_tokenizer(tokenizer)
        self._setup_transform()
        self._load_dataset(hf_dataset)

    def _setup_tokenizer(self, tokenizer):
        """Initialise or configure the tokenizer and cache custom token IDs."""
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

        additional_special = [
            tok for tok in get_all_custom_tokens() if tok not in self.tokenizer.get_vocab()
        ]
        if additional_special:
            self.tokenizer.add_special_tokens({"additional_special_tokens": additional_special})

        self.cfg.pad_token_id = self.tokenizer.pad_token_id
        self.cfg.bos_token_id = (
            self.tokenizer.bos_token_id
            if self.tokenizer.bos_token_id is not None
            else self.tokenizer.pad_token_id
        )
        self.cfg.eos_token_id = self.tokenizer.eos_token_id
        self.cfg.image_token_id = self.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        self.cfg.action_token_id = self.tokenizer.convert_tokens_to_ids(ACTION_TOKEN)
        self.cfg.state_token_id = self.tokenizer.convert_tokens_to_ids(STATE_TOKEN)

    def _setup_transform(self):
        self.img_transform = build_image_transform(
            self.cfg.img_size, self.cfg.img_mean, self.cfg.img_std
        )

    def _load_dataset(self, hf_dataset):
        """Load the HuggingFace dataset (or accept a pre-loaded one)."""
        if hf_dataset is not None:
            self.dataset = hf_dataset
            self._build_index()
            return

        from datasets import load_dataset

        logger.info("Loading {} / {} [{}] …", self.cfg.dataset_name, self.cfg.subset, self.cfg.split)
        self.dataset = load_dataset(
            self.cfg.dataset_name,
            name=self.cfg.subset,
            split=self.cfg.split,
            streaming=self.cfg.streaming,
            cache_dir=self.cfg.cache_dir,
        )
        if self.cfg.max_samples is not None and self.cfg.max_samples < len(self.dataset):
            self.dataset = self.dataset.select(range(self.cfg.max_samples))
            logger.info("Truncated to {} samples (--max_samples)", len(self.dataset))

        logger.info("Dataset loaded: {} samples", len(self.dataset))
        logger.info("Building pair index (splitting multi-turn conversations)...")
        self._build_index()

    def _build_index(self):
        """Build cumulative pair counts mapping flat indices to ``(sample_idx, pair_idx)``."""
        n_samples = len(self.dataset)
        counts = np.empty(n_samples, dtype=np.int32)
        for i in range(n_samples):
            conv = self.dataset[i].get("conversation", [])
            n_pairs = 0
            j = 0
            while j < len(conv):
                role = conv[j].get("from", conv[j].get("role", "")).lower()
                if role in ("human", "user") and j + 1 < len(conv):
                    next_role = conv[j + 1].get("from", conv[j + 1].get("role", "")).lower()
                    if next_role not in ("human", "user"):
                        n_pairs += 1
                        j += 2
                        continue
                j += 1
            counts[i] = max(n_pairs, 1)

        self._cum_pairs = np.cumsum(counts)
        self._total_items = int(self._cum_pairs[-1])
        logger.info(
            "Expanded to {} items ({} samples × avg {:.1f} pairs)",
            self._total_items, n_samples, self._total_items / max(n_samples, 1),
        )

    def _virtual_to_real(self, idx: int) -> tuple[int, int]:
        """Map a flat virtual index -> ``(sample_idx, pair_idx)`` via binary search."""
        sample_idx = int(np.searchsorted(self._cum_pairs, idx, side="right"))
        pair_idx = idx if sample_idx == 0 else idx - int(self._cum_pairs[sample_idx - 1])
        return sample_idx, pair_idx

    def __len__(self) -> int:
        return self._total_items

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample_idx, pair_idx = self._virtual_to_real(idx)
        sample = self.dataset[sample_idx]

        own, future = self._split_images(sample, pair_idx)
        images = self._process_images({"image": own})
        future_frames = self._process_images({"image": future}) if future else None

        input_ids, attention_mask, labels = self._process_conversation(
            sample, pair_idx=pair_idx, max_images=len(own), predicts_frames=future_frames is not None
        )

        actions, action_mask = self._process_actions(sample)
        if not (input_ids == self.cfg.action_token_id).any():
            actions, action_mask = actions[:0], action_mask[:0]

        states, state_mask = self._process_states(sample)
        item = {
            "images": images,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "actions": actions,
            "action_mask": action_mask,
            "states": states,
            "state_mask": state_mask,
            "num_images": images.size(0),
            "pad_token_id": self.cfg.pad_token_id,
        }
        if future_frames is not None:
            item["future_frames"] = future_frames
        return item
