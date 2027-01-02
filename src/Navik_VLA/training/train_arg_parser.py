"""Command-line arguments of ``hale-wam-train`` (model, data, optimisation, distributed, YAML)."""

from __future__ import annotations

import argparse
import sys

from Navik_VLA.training.engine.data_arg_group import DataArgGroup
from Navik_VLA.training.engine.model_arg_group import ModelArgGroup
from Navik_VLA.training.engine.training_arg_group import TrainingArgGroup
from Navik_VLA.training.webdataset_cli import WebDatasetCliOptions


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The CLI; with ``--config run.yaml`` the YAML supplies the defaults and flags still win."""
    p = argparse.ArgumentParser(description="Train Navik-VLA")
    p.add_argument(
        "--config",
        default=None,
        metavar="YAML",
        help="Hale-VLM-style run config (configs/*.yaml, `inherits:` supported); command-line "
             "flags override its values",
    )
    p.add_argument(
        "--model_option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="set any NavikVLMConfig field, e.g. emb_dim=256, use_moe=false (repeatable)",
    )
    DataArgGroup.register(p)  # dataset, horizon, geometry, action-token options
    TrainingArgGroup.register(p)  # optimizer, device, logging, checkpoint, visualization options
    ModelArgGroup.register(p)  # vision encoder, validation, dual-system, LLM backbone options
    WebDatasetCliOptions.add_arguments(p)  # optional WebDataset shard cache options

    known, _ = p.parse_known_args(argv)
    if known.config:
        from Navik_VLA.core.config.run_config import (
            load_vla_config,  # lazy: needs HaleBlocks (pydantic schemas)
        )

        run = load_vla_config(known.config)
        p.set_defaults(**run.train_arguments(), model_overrides=run.model_overrides(), run_variant=run.variant)
    args = p.parse_args(argv)
    args.argv = list(sys.argv[1:] if argv is None else argv)  # recorded next to the checkpoints
    return args
