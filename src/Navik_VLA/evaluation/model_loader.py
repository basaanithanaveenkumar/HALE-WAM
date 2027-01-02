"""Load a trained Navik-VLA from a checkpoint."""

from __future__ import annotations

import torch
from loguru import logger

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.nn.models.navik_vla import NavikVLM
from Navik_VLA.training.checkpoint_loader import CheckpointLoader


# Checkpoint loading
def load_model(ckpt_path: str, device: torch.device):
    """Load model from a training checkpoint."""
    ckpt = CheckpointLoader.load(ckpt_path, map_location=device, weights_only=False)

    # The config saved with the weights describes the architecture.
    config = ckpt.get("config", NavikVLMConfig())
    model = NavikVLM(config=config).to(device)
    miss, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if miss:
        logger.warning(
            "Strict load skipped: {} missing keys (e.g. new visual DiT head)",
            len(miss),
        )
    if unexpected:
        logger.warning("{} unexpected keys dropped from checkpoint", len(unexpected))
    model.eval()

    logger.info(
        "Loaded checkpoint from {}  (epoch {}, step {})",
        ckpt_path,
        ckpt.get("epoch", -1),
        ckpt.get("global_step", -1),
    )
    return model, config
