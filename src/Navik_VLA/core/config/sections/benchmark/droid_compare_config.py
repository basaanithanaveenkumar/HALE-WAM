"""One DROID comparison, as read from YAML."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field

from Navik_VLA.core.config.sections.benchmark.compared_run import ComparedRun
from Navik_VLA.core.config.sections.vita import VitaModelConfig, VitaTrainConfig


class DroidCompareConfig(StrictModel):
    """``configs/droid/droid_compare.yaml``. The first run is the baseline and feeds the VITA head."""

    runs: list[ComparedRun] = Field(min_length=1)
    data_root: str
    output_dir: str = "outputs/droid_compare"
    devices: list[str] = Field(default_factory=lambda: ["gpu", "cpu"])
    score_device: str = "auto"
    action_steps: list[int] = Field(default_factory=lambda: [24, 10, 4, 1])
    frame_steps: list[int] = Field(default_factory=lambda: [4, 1])
    batch_sizes: list[int] = Field(default_factory=lambda: [1, 4, 16])
    training_batch_size: int = 4
    repeats: int = 30
    training_repeats: int = 20
    noise_seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    vita_seeds: list[int] = Field(default_factory=lambda: [0, 1])
    vita_rollout_steps: list[int] = Field(default_factory=lambda: [1])
    vita_eval_steps: list[int] = Field(default_factory=lambda: [1, 2, 10])
    vita_model: VitaModelConfig = Field(default_factory=VitaModelConfig)
    vita_train: VitaTrainConfig = Field(default_factory=VitaTrainConfig)
