"""Training and loss settings of the toy VITA run."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel


class VitaTrainConfig(StrictModel):
    """Loss weights and rollout steps follow the paper; the rest suits a laptop."""

    steps: int = 3000
    batch_size: int = 128
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    fm_weight: float = 1.0
    ae_weight: float = 0.5
    fla_weight: float = 0.25
    rollout_steps: int = 1
    log_every: int = 500
