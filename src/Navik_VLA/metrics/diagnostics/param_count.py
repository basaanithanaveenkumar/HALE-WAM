"""Utility functions for counting and logging trainable & non-trainable model parameters."""

from __future__ import annotations

import torch.nn as nn
from loguru import logger


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    """Return the total (or trainable) parameter count of ``module``."""
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())


def log_module_parameters(
    model: nn.Module,
    model_name: str = "Model",
    logger_fn=None,
) -> dict[str, dict[str, int]]:
    """Log Total, Trainable, and Non-trainable parameter counts per top-level submodule."""
    log = logger_fn or logger

    total_all = count_parameters(model, trainable_only=False)
    trainable_all = count_parameters(model, trainable_only=True)
    frozen_all = total_all - trainable_all

    log.info("=" * 74)
    log.info("  {} - Parameter Summary", model_name)
    log.info("=" * 74)
    log.info("  {:<28s} {:>12s} {:>12s} {:>14s}", "Module", "Total", "Trainable", "Non-trainable")
    log.info("-" * 74)

    stats: dict[str, dict[str, int]] = {}
    for name, child in model.named_children():
        breakdown_fn = getattr(child, "parameter_breakdown", None)
        if callable(breakdown_fn):
            for sub_name, total, trainable in breakdown_fn():
                frozen = total - trainable
                stats[sub_name] = {"total": total, "trainable": trainable, "non_trainable": frozen}
                log.info(
                    "  {:<28s} {:>10.2f}M {:>10.2f}M {:>12.2f}M",
                    sub_name,
                    total / 1e6,
                    trainable / 1e6,
                    frozen / 1e6,
                )
            continue
        total = count_parameters(child, trainable_only=False)
        trainable = count_parameters(child, trainable_only=True)
        frozen = total - trainable
        stats[name] = {"total": total, "trainable": trainable, "non_trainable": frozen}
        log.info(
            "  {:<28s} {:>10.2f}M {:>10.2f}M {:>12.2f}M",
            name,
            total / 1e6,
            trainable / 1e6,
            frozen / 1e6,
        )

    log.info("-" * 74)
    pct = (100.0 * trainable_all / total_all) if total_all > 0 else 0.0
    log.info(
        "  {:<28s} {:>10.2f}M {:>10.2f}M {:>12.2f}M ({:.1f}% trainable)",
        "TOTAL",
        total_all / 1e6,
        trainable_all / 1e6,
        frozen_all / 1e6,
        pct,
    )
    log.info("=" * 74)

    stats["TOTAL"] = {"total": total_all, "trainable": trainable_all, "non_trainable": frozen_all}
    return stats
