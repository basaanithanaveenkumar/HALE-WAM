"""The tokenizer and image transform used at inference: the same as in training."""

from __future__ import annotations

import torch
from PIL import Image

from Navik_VLA.data.datasets.eo_dataset import EODatasetConfig
from Navik_VLA.data.datasets.eo_dataset.eo_dataset import build_image_transform


# Tokenizer helper
def get_tokenizer(max_seq_len: int = 512):
    """Return the same tokenizer used during training."""
    from transformers import AutoTokenizer

    from Navik_VLA.core.config.tokens import get_all_custom_tokens

    # 1. Load the base tokenizer. 2. Add a pad token and the VLA's special tokens.
    tok = AutoTokenizer.from_pretrained(
        "HuggingFaceTB/cosmo2-tokenizer", trust_remote_code=True
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Add the same custom special tokens that the dataloaders add
    to_add = [t for t in get_all_custom_tokens() if t not in tok.get_vocab()]
    if to_add:
        tok.add_special_tokens({"additional_special_tokens": to_add})

    return tok


# Image pre-processing (matches dataloader)
def preprocess_image(img_path: str, img_size: int = 224) -> torch.Tensor:
    """Load and transform a single image -> [1, 3, H, W]."""
    img = Image.open(img_path).convert("RGB")
    # Same resize and normalisation statistics as the datasets the model was trained on.
    stats = EODatasetConfig()
    transform = build_image_transform(img_size, stats.img_mean, stats.img_std)
    return transform(img).unsqueeze(0)  # [1, 3, H, W]
