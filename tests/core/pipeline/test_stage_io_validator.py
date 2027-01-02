"""Unit tests for Section 9.4 StageIOValidator."""

from __future__ import annotations

from pathlib import Path

import pytest

from Navik_VLA.core.pipeline.stage_io_validator import StageIOValidator


class TestStageIOValidator:
    """Tests for StageIOValidator input and output artifact contract checks."""

    def test_check_inputs_passes_when_all_exist(self, tmp_path: Path) -> None:
        stage_dir = tmp_path / "eval"
        stage_dir.mkdir(parents=True)
        ckpt = tmp_path / "train" / "model.pt"
        ckpt.parent.mkdir(parents=True)
        ckpt.write_bytes(b"weights")

        validator = StageIOValidator()
        validator.check_inputs(
            stage_name="eval",
            stage_dir=stage_dir,
            required_paths={"checkpoint": ckpt},
        )

    def test_check_inputs_raises_with_stage_and_path_when_missing(
        self, tmp_path: Path
    ) -> None:
        stage_dir = tmp_path / "eval"
        stage_dir.mkdir(parents=True)
        missing_ckpt = tmp_path / "disabled_train" / "checkpoint.pt"

        validator = StageIOValidator()
        with pytest.raises(Exception) as exc_info:
            validator.check_inputs(
                stage_name="eval",
                stage_dir=stage_dir,
                required_paths={"checkpoint": missing_ckpt},
            )
        exc_type = type(exc_info.value).__name__
        assert exc_type == "FileNotFoundError" or "NodeError" in [
            cls.__name__ for cls in type(exc_info.value).__mro__
        ]
        msg = str(exc_info.value)
        assert "eval" in msg
        assert str(missing_ckpt) in msg or missing_ckpt.name in msg

    def test_check_outputs_passes_when_all_exist(self, tmp_path: Path) -> None:
        stage_dir = tmp_path / "train"
        stage_dir.mkdir(parents=True)
        metrics_file = stage_dir / "metrics.json"
        metrics_file.write_text("{}", encoding="utf-8")

        validator = StageIOValidator()
        validator.check_outputs(
            stage_name="train",
            stage_dir=stage_dir,
            required_paths={"metrics": metrics_file},
        )

    def test_check_outputs_raises_with_stage_and_artifact_when_missing(
        self, tmp_path: Path
    ) -> None:
        stage_dir = tmp_path / "train"
        stage_dir.mkdir(parents=True)
        missing_artifact = stage_dir / "checkpoint.pt"

        validator = StageIOValidator()
        with pytest.raises(Exception) as exc_info:
            validator.check_outputs(
                stage_name="train",
                stage_dir=stage_dir,
                required_paths={"checkpoint": missing_artifact},
            )
        msg = str(exc_info.value)
        assert "train" in msg
        assert str(missing_artifact) in msg or missing_artifact.name in msg
