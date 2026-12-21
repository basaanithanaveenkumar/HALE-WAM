"""Length of the run, evaluation, checkpoints and logging."""

from __future__ import annotations

from typing import Literal

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class TrainConfig(StrictModel):
    """Settings shared by every algorithm."""

    total_steps: int = Field(1_000_000, gt=0)
    seed: int = 0
    device: str = "auto"
    #: small networks run fastest on one CPU thread
    torch_threads: int = Field(1, gt=0)
    #: ``linear`` lowers every learning rate to 0 at ``total_steps``
    lr_schedule: Literal["constant", "linear"] = "constant"
    #: updates between two log lines
    log_every: int = Field(1, gt=0)
    eval_every_steps: int = Field(50_000, gt=0)
    eval_episodes: int = Field(10, gt=0)
    checkpoint_every_steps: int = Field(100_000, gt=0)
    output_dir: str = "outputs/rl_mujoco/run"
    tensorboard: bool = True
