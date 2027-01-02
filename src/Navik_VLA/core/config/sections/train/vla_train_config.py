"""VLA Train Config."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from Navik_VLA.core.config.sections.base import VLASection

from .checkpoint_config import CheckpointConfig
from .optimizer_config import OptimizerConfig


class VLATrainConfig(VLASection):
    """Optimizer, schedule, precision, and checkpointing options under ``train``."""

    ARGS = {
        "epochs": "epochs",
        "batch_size": "batch_size",
        "lr": "lr",
        "finetune_lr": "finetune_lr",
        "weight_decay": "weight_decay",
        "ema_decay": "ema_decay",
        "grad_clip": "grad_clip",
        "grad_accum_steps": "grad_accum_steps",
        "action_loss_weight": "action_loss_weight",
        "resume": "resume",
        "init_from": "init_from",
        "nproc": "nproc",
        "precision": "precision",
    }

    epochs: int = 5
    batch_size: int = 1
    lr: float = 1e-4
    finetune_lr: float | None = Field(None, gt=0.0)  # optional lower LR strictly for LoRA finetuning params
    weight_decay: float = 0.01
    ema_decay: float = 0.999               # 0.0 disables EMA; 0.999 tracks shadow weights & saves navik_vla_best_ema.pt
    grad_clip: float = 1.0
    grad_accum_steps: int = 1
    action_loss_weight: float = 1.0
    precision: Literal["auto", "fp32", "bf16", "fp16"] = "auto"  # auto picks bf16 on MPS & Ampere+ CUDA
    resume: str | None = None              # checkpoint .pt to resume training (model + optimizer)
    init_from: str | None = None           # earlier-stage checkpoint .pt to warm-start model weights (fresh optimizer)
    nproc: int = 0                         # DDP processes; 0 = every visible CUDA GPU
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
