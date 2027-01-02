"""Registry of RoboEval Apache-2.0 bimanual manipulation task specifications."""

from __future__ import annotations

import json
from pathlib import Path

from Navik_VLA.simulation.tasks.roboeval_task_spec import RoboEvalTaskSpec

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEFAULT_INSTRUCTIONS_DIR = _REPO_ROOT / "ext_pkgs" / "RoboEval" / "roboeval" / "envs" / "instructions"


class RoboEvalTaskSuite:
    """Loads Apache-2.0 task specs and instructions from ``ext_pkgs/RoboEval``."""

    DEFAULT_TASK = "lift_pot"
    SPECS: dict[str, RoboEvalTaskSpec] = {
        "lift_pot": RoboEvalTaskSpec(
            task_family="lift_pot",
            object_name="kitchen pot",
            default_instruction="Lift the pot off the counter using both hands.",
            success_height=0.08,
        ),
        "lift_tray": RoboEvalTaskSpec(
            task_family="lift_tray",
            object_name="tray",
            default_instruction="Use both grippers to lift the tray cleanly off the table.",
            success_height=0.07,
        ),
        "pack_box": RoboEvalTaskSpec(
            task_family="pack_box",
            object_name="box item",
            default_instruction="Pick up the item and pack it into the box using both arms.",
            success_height=0.06,
        ),
        "cube_handover": RoboEvalTaskSpec(
            task_family="cube_handover",
            object_name="cube",
            default_instruction="Hand over the cube from one Franka Panda arm to the other.",
            success_height=0.06,
        ),
        "rotate_valve": RoboEvalTaskSpec(
            task_family="rotate_valve",
            object_name="valve",
            default_instruction="Grasp and rotate the valve with the bimanual Panda arms.",
            success_height=0.04,
        ),
    }

    @classmethod
    def get_instructions(
        cls,
        task_family: str,
        instructions_dir: Path | None = None,
    ) -> list[str]:
        """Return official RoboEval instruction phrasings from the submodule when available."""
        if task_family not in cls.SPECS:
            raise ValueError(
                f"unknown RoboEval task {task_family!r}; choose from {sorted(cls.SPECS)}"
            )
        base_dir = instructions_dir or _DEFAULT_INSTRUCTIONS_DIR
        json_path = base_dir / f"{task_family}.json"
        if json_path.is_file():
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            items = payload.get("instructions")
            if isinstance(items, list) and items:
                return [str(s) for s in items]
        return [cls.SPECS[task_family].default_instruction]

    @classmethod
    def get_spec(cls, task_family: str) -> RoboEvalTaskSpec:
        """Return the :class:`RoboEvalTaskSpec` for ``task_family``."""
        if task_family not in cls.SPECS:
            raise ValueError(
                f"unknown RoboEval task {task_family!r}; choose from {sorted(cls.SPECS)}"
            )
        return cls.SPECS[task_family]
