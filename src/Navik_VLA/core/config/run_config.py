"""The Navik-VLA run config: one YAML file -> ``scripts/train.py`` arguments + ``NavikVLMConfig``.

Same layout and loader as Hale-VLM (HaleBlocks' registered pydantic schemas, ``inherits:`` for
YAML inheritance)::

    variant: navik_vla_qwen3_5
    model:
      vision: {encoder: siglip, projector_type: qformer, qformer: {num_queries: 32}}
      llm: {backbone: qwen3.5-4b-base, use_lora: true, lora_r: 16}
      dual_system: {preset: openhelix, async_steps: 60}
    train: {epochs: 10, batch_size: 8, lr: 1.0e-4}
    data: {dataset: droid, droid: {data_root: /data/droid_100}}

``python scripts/train.py --config configs/base.yaml [--any_flag value ...]``: the YAML provides
the defaults, flags given on the command line still win. Only keys present in the YAML are
forwarded; everything else keeps the script's / ``NavikVLMConfig``'s own default. Needs
HaleBlocks (``pip install -e '.[config]'``).
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import yaml
from hale_core.config import load_registered_config
from hale_core.config.sections.common import StrictModel
from hale_core.registry import register_config
from pydantic import Field

from Navik_VLA.core.config.sections import (
    VLADataConfig,
    VLAEvalConfig,
    VLALoggingConfig,
    VLAModelConfig,
    VLATrainConfig,
    VLAVizConfig,
)


@register_config("vla")
class VLARunConfig(StrictModel):
    """Full configuration of one Navik-VLA training run."""

    variant: str = "navik_vla"
    device: str | None = None              # cpu / cuda / cuda:1 / mps; None = cuda if available
    model: VLAModelConfig = Field(default_factory=VLAModelConfig)
    train: VLATrainConfig = Field(default_factory=VLATrainConfig)
    data: VLADataConfig = Field(default_factory=VLADataConfig)
    eval: VLAEvalConfig = Field(default_factory=VLAEvalConfig)
    logging: VLALoggingConfig = Field(default_factory=VLALoggingConfig)
    viz: VLAVizConfig = Field(default_factory=VLAVizConfig)

    def sections(self) -> list[Any]:
        return [self.model, self.train, self.data, self.eval, self.logging, self.viz]

    def train_arguments(self) -> dict[str, Any]:
        """``{scripts/train.py argparse dest: value}`` for every key the YAML sets."""
        # Each YAML section contributes its command-line equivalents.
        out: dict[str, Any] = {}
        for section in self.sections():
            out.update(section.train_arguments())
        if "device" in self.model_fields_set and self.device is not None:
            out["device"] = self.device
        # Derive world-model predicted frame count from physical horizon * world_model_fps when unset.
        if (
            self.model.world_model.choice != "none"
            and out.get("num_predict_frames") is None
            and self.data.prediction_horizon_seconds is not None
            and self.data.prediction_horizon_seconds > 0
        ):
            per_cam = max(
                1,
                int(
                    Decimal(str(self.data.prediction_horizon_seconds * self.data.world_model_fps)).quantize(
                        Decimal("1"), rounding=ROUND_HALF_UP
                    )
                ),
            )
            if self.data.dataset == "simulation_bc":
                n_pred_cams = max(1, len(self.data.sim_predict_cameras or self.data.sim_cameras))
            elif self.data.dataset == "droid" and self.data.droid.cameras:
                n_pred_cams = max(1, len(self.data.droid.cameras))
            else:
                n_pred_cams = 1
            out["num_predict_frames"] = per_cam * n_pred_cams
        return out

    def model_overrides(self) -> dict[str, Any]:
        """``{NavikVLMConfig field: value}`` for architecture keys the CLI has no flag for."""
        out: dict[str, Any] = {}
        for section in self.sections():
            out.update(section.model_overrides())
        return out


def load_vla_config(path: str | Path) -> VLARunConfig:
    """Load ``path`` (following ``inherits:``) and validate it as a :class:`VLARunConfig`."""
    cfg = load_registered_config(path, schema="vla")
    assert isinstance(cfg, VLARunConfig)
    return cfg


def save_resolved_config(source: str | Path, destination: str | Path, argv: list[str] | None = None) -> Path:
    """Write ``source`` with its inheritance resolved to ``destination``.

    Only keys set somewhere in the ``inherits:`` chain are written (unset keys keep the code's
    defaults, and an unset dual-system option must stay unset rather than become ``null``).
    ``argv`` (the command line) is stored as a comment: flags given there override the YAML.
    """
    # Load, validate and write the config back with a note of where it came from.
    cfg = load_vla_config(source)
    header = f"# resolved from {Path(source).resolve()}\n"
    if argv:
        header += f"# command-line overrides: {' '.join(argv)}\n"
    destination = Path(destination)
    destination.write_text(header + yaml.safe_dump(cfg.model_dump(mode="json", exclude_unset=True), sort_keys=False))
    return destination
