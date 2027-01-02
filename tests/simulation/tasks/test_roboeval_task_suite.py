"""Unit tests for RoboEvalTaskSuite task specs and instruction loading."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
from pathlib import Path

import pytest

from Navik_VLA.simulation.tasks.roboeval_task_suite import (
    RoboEvalTaskSpec,
    RoboEvalTaskSuite,
)

EXPECTED_FAMILIES = (
    "lift_pot",
    "lift_tray",
    "pack_box",
    "cube_handover",
    "rotate_valve",
)


class TestRoboEvalTaskSuite:
    """Contract tests for the Apache-2.0 RoboEval task registry."""

    def test_default_task_and_spec_keys(self) -> None:
        assert RoboEvalTaskSuite.DEFAULT_TASK == "lift_pot"
        assert set(RoboEvalTaskSuite.SPECS.keys()) == set(EXPECTED_FAMILIES)

    @pytest.mark.parametrize("family", EXPECTED_FAMILIES)
    def test_get_spec_returns_valid_frozen_spec(self, family: str) -> None:
        spec = RoboEvalTaskSuite.get_spec(family)
        assert isinstance(spec, RoboEvalTaskSpec)
        assert spec == RoboEvalTaskSuite.SPECS[family]
        assert spec.task_family == family
        assert isinstance(spec.object_name, str) and spec.object_name.strip()
        assert isinstance(spec.default_instruction, str) and spec.default_instruction.strip()
        assert spec.success_height > 0.0
        assert spec.max_steps > 0

        with pytest.raises(FrozenInstanceError):
            spec.success_height = 999.0  # type: ignore[misc]

    @pytest.mark.parametrize("unknown", ["unknown_task", "", "Lift_Pot", "lift_pot "])
    def test_get_spec_unknown_task_raises(self, unknown: str) -> None:
        with pytest.raises(ValueError):
            RoboEvalTaskSuite.get_spec(unknown)

    @pytest.mark.parametrize("family", EXPECTED_FAMILIES)
    def test_get_instructions_default_source_non_empty(self, family: str) -> None:
        instructions = RoboEvalTaskSuite.get_instructions(family)
        assert isinstance(instructions, list)
        assert len(instructions) >= 1
        assert all(isinstance(text, str) and text.strip() for text in instructions)

    @pytest.mark.parametrize("family", EXPECTED_FAMILIES)
    def test_get_instructions_reads_json_file(self, family: str, tmp_path: Path) -> None:
        payload = {"instructions": ["p1", "p2"]}
        (tmp_path / f"{family}.json").write_text(json.dumps(payload), encoding="utf-8")

        instructions = RoboEvalTaskSuite.get_instructions(family, instructions_dir=tmp_path)
        assert instructions == ["p1", "p2"]

    @pytest.mark.parametrize("family", EXPECTED_FAMILIES)
    def test_get_instructions_missing_dir_falls_back(self, family: str, tmp_path: Path) -> None:
        missing_dir = tmp_path / "no_instructions_here"
        instructions = RoboEvalTaskSuite.get_instructions(family, instructions_dir=missing_dir)
        spec = RoboEvalTaskSuite.get_spec(family)

        assert isinstance(instructions, list)
        assert len(instructions) >= 1
        assert all(isinstance(text, str) and text.strip() for text in instructions)
        assert spec.default_instruction in instructions

    @pytest.mark.parametrize("unknown", ["unknown_task", "", "open_door"])
    def test_get_instructions_unknown_task_raises(self, unknown: str, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            RoboEvalTaskSuite.get_instructions(unknown)

        with pytest.raises(ValueError):
            RoboEvalTaskSuite.get_instructions(unknown, instructions_dir=tmp_path)
