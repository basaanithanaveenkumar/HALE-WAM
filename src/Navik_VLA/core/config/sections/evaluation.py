"""``eval``: held-out validation (losses + action metrics, ``training/evaluator.py``)."""

from __future__ import annotations

from Navik_VLA.core.config.sections.base import VLASection


class VLAEvalConfig(VLASection):
    ARGS = {"val_fraction": "val_fraction", "val_seed": "val_seed", "every_n_epochs": "eval_every",
            "every_n_steps": "eval_every_steps",
            "max_batches": "eval_max_batches", "flow_steps": "eval_flow_steps"}

    val_fraction: float = 0.0              # share of training samples held out (0 = off)
    val_seed: int = 0
    every_n_epochs: int = 1
    every_n_steps: int = 0                 # mid-epoch held-out validation interval (0 = off)
    max_batches: int | None = None
    flow_steps: int | None = None          # Euler steps when sampling actions
