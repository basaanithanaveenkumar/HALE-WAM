"""Stage input/output artifact validator for Section 9.4 pipelines."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path


class StageIOValidator:
    """Verifies declared stage input and output artifacts exist before and after execution."""

    def check_inputs(
        self,
        stage_name: str,
        stage_dir: Path,
        required_paths: Mapping[str, Path],
    ) -> None:
        """Raise ``FileNotFoundError`` if any required input path for ``stage_name`` is missing."""
        _ = stage_dir  # retained for stage-scoped contract signature
        for label, path in required_paths.items():
            target = Path(path)  # normalize to Path
            if not target.exists():
                raise FileNotFoundError(
                    f"Stage '{stage_name}' missing required input '{label}': {target}"
                )

    def check_outputs(
        self,
        stage_name: str,
        stage_dir: Path,
        required_paths: Mapping[str, Path],
    ) -> None:
        """Raise ``FileNotFoundError`` if any required output path for ``stage_name`` is missing."""
        _ = stage_dir  # retained for stage-scoped contract signature
        for label, path in required_paths.items():
            target = Path(path)  # normalize to Path
            if not target.exists():
                raise FileNotFoundError(
                    f"Stage '{stage_name}' failed to produce output '{label}': {target}"
                )
