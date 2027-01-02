"""Training data."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from Navik_VLA.core.config.sections.base import VLASection
from Navik_VLA.core.exceptions import NavikVLAConfigError

from .camera_data_config import CameraDataConfig
from .droid_config import DroidConfig
from .hf_stream_config import HFStreamConfig
from .language_config import LanguageConfig
from .moma_config import MomaConfig
from .temporal_curriculum_config import TemporalCurriculumConfig
from .web_dataset_section import WebDatasetSection


class VLADataConfig(VLASection):
    """Training data.

    ``dataset``: ``eo`` (EO-Data1.5M from the Hub, ``subset``), ``moma`` (``moma.data_root``)
    or ``droid`` (``droid.data_root``),
    or ``language`` (``language``: a text dataset, no robot data).
    """

    ARGS = {
        "dataset": "dataset",
        "subset": "subset",
        "template": "prompt_template",
        "num_workers": "num_workers",
        "max_seq_len": "max_seq_len",
        "max_samples": "max_samples",
        "max_episodes": "max_episodes",
        "sim_cameras": "sim_cameras",
        "sim_predict_cameras": "sim_predict_cameras",
        "sim_task": "sim_task",
        "sim_num_tasks": "sim_num_tasks",
        "prediction_horizon_seconds": "prediction_horizon_seconds",
        "history_horizon_seconds": "history_horizon_seconds",
        "stride_horizon_seconds": "stride_horizon_seconds",
        "world_model_fps": "world_model_fps",
        "system_prompt": "system_prompt",
    }

    dataset: Literal[
        "eo",
        "moma",
        "droid",
        "language",
        "hf_stream",
        "egocentric",
        "simulation_bc",
        "libero",
        "airbot_mmk2",
        "pretrain_mix",
    ] = "eo"
    subset: str = "interleave-temporal"
    #: LLaMA-Factory style conversation template ("auto", "chatml", "qwen", "llama3", "gemma", "mistral", "alpaca", "vicuna", "plain")
    template: str = "auto"
    num_workers: int = 4
    max_seq_len: int = 256
    max_samples: int | None = 2000         # null = the whole dataset
    max_episodes: int | None = Field(None, ge=1)  # optional cap on distinct episodes (e.g. 1 for smoke overfit)
    sim_cameras: list[str] = Field(default_factory=lambda: ["head", "left/wrist", "right/wrist"])
    sim_predict_cameras: list[str] | None = None
    sim_task: Literal[
        "transfer",
        "hurdle_transfer",
        "multi_task",
        "lift_pot",
        "lift_tray",
        "pack_box",
        "cube_handover",
        "rotate_valve",
    ] = "lift_pot"
    sim_num_tasks: int = Field(50, ge=1, le=100)
    #: Shared physical horizon (s) for both world-model future frames and action chunk; None = legacy frame_stride
    prediction_horizon_seconds: float | None = 3.0
    #: Physical span (s) of past+current input frames and states; None = single current state
    history_horizon_seconds: float | None = 1.0
    #: Sliding-window anchor stride (s) across each episode; None = non-overlapping prediction_horizon_seconds
    stride_horizon_seconds: float | None = 1.0
    #: Sampling rate (fps) used to derive num_predict_frames from prediction_horizon_seconds
    world_model_fps: float = Field(2.0, gt=0.0)
    #: Optional custom system prompt (LLaMA-Factory style); None keeps the default VLA system prompt
    system_prompt: str | None = None
    droid: DroidConfig = Field(default_factory=DroidConfig)
    hf_stream: HFStreamConfig = Field(default_factory=HFStreamConfig)
    moma: MomaConfig = Field(default_factory=MomaConfig)
    language: LanguageConfig = Field(default_factory=LanguageConfig)
    camera: CameraDataConfig = Field(default_factory=CameraDataConfig)
    temporal_curriculum: TemporalCurriculumConfig = Field(default_factory=TemporalCurriculumConfig)
    webdataset: WebDatasetSection = Field(default_factory=WebDatasetSection)

    @model_validator(mode="after")
    def _validate_template(self) -> VLADataConfig:
        if self.template != "auto":
            from Navik_VLA.core.prompts import PROMPT_TEMPLATES

            if self.template not in PROMPT_TEMPLATES:
                raise NavikVLAConfigError(
                    f"unknown data.template {self.template!r}; choose 'auto' or one of {sorted(PROMPT_TEMPLATES.module_dict)}"
                )
        return self

    def train_arguments(self) -> dict[str, object]:
        out = super().train_arguments()
        if self.temporal_curriculum.enabled:
            out["temporal_curriculum"] = self.temporal_curriculum
        return out
