"""Helion-style training engine subpackage re-exporting core runner and trainer utilities."""

from __future__ import annotations

from typing import Any

__all__ = [
    "EpochRunner",
    "EpochRunnerConfig",
    "Evaluator",
    "ModelEMA",
    "TeacherTargetAnnotator",
    "VLAEvaluator",
    "resolve_amp_dtype",
    "train_lean",
]


def __getattr__(name: str) -> Any:
    """Lazy-load re-exports so submodule imports never trigger circular imports."""
    if name == "resolve_amp_dtype":
        from Halo_VLA.training.amp_precision import resolve_amp_dtype

        return resolve_amp_dtype
    if name == "EpochRunner":
        from Halo_VLA.training.epoch_runner import EpochRunner

        return EpochRunner
    if name == "EpochRunnerConfig":
        from Halo_VLA.training.epoch_runner_config import EpochRunnerConfig

        return EpochRunnerConfig
    if name in ("VLAEvaluator", "Evaluator"):
        from Halo_VLA.training.evaluator import VLAEvaluator

        return VLAEvaluator
    if name == "train_lean":
        from Halo_VLA.training.lean_trainer import train_lean

        return train_lean
    if name == "ModelEMA":
        from Halo_VLA.training.model_ema import ModelEMA

        return ModelEMA
    if name == "TeacherTargetAnnotator":
        from Halo_VLA.training.teacher_target_annotator import TeacherTargetAnnotator

        return TeacherTargetAnnotator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
