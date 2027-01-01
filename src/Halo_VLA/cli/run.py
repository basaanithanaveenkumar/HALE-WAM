"""Unified Section 9.5 CLI entrypoint for executing YAML recipes."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from loguru import logger

from Halo_VLA.core.errors.node_error import NodeError
from Halo_VLA.core.pipeline.pipeline_runner import PipelineRunner
from Halo_VLA.core.pipeline.recipe_loader import RecipeLoader


class RecipeCliRunner:
    """Runs a Section 9.4 recipe with single-site ``NodeError`` handling and logging."""

    def execute(
        self,
        config_path: str | Path,
        resume: str | Path | None = None,
        output_root: str | Path | None = None,
        stages: list[str] | None = None,
    ) -> dict[str, Any]:
        """Load and run ``config_path`` via ``RecipeLoader`` and ``PipelineRunner``."""
        resolved = RecipeLoader().load(config_path)  # load and validate upfront
        root = output_root if output_root is not None else "outputs/recipes"  # default root
        runner = PipelineRunner(resolved, output_root=root)  # build runner
        return runner.run(resume=resume, stages_filter=stages)  # execute pipeline


def _build_parser() -> argparse.ArgumentParser:
    """Construct the command-line parser for recipe execution."""
    parser = argparse.ArgumentParser(prog="hale-wam-run")  # CLI name
    parser.add_argument("--config", required=True, help="Path to recipe YAML config.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to resume from.")
    parser.add_argument("--output-root", default=None, help="Optional root directory for outputs.")
    parser.add_argument(
        "--stage",
        action="append",
        default=None,
        help="Optional stage name to run (repeatable, e.g. --stage pretrain).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, invoke ``RecipeCliRunner.execute``, and return exit code."""
    args = _build_parser().parse_args(argv)  # parse flags
    try:
        RecipeCliRunner().execute(
            config_path=args.config,
            resume=args.resume,
            output_root=args.output_root,
            stages=args.stage,
        )
        return 0
    except (NodeError, FileNotFoundError, Exception) as exc:
        logger.error("Recipe execution failed: {}", exc)  # single error log site
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
