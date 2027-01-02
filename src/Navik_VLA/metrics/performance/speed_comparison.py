"""Latency and throughput of several trained models, measured side by side."""

from __future__ import annotations

import os
from dataclasses import asdict

import torch
from loguru import logger

from Navik_VLA.core.config.sections.benchmark import DroidCompareConfig
from Navik_VLA.evaluation.benchmark.droid_episode import DroidEpisode
from Navik_VLA.evaluation.benchmark.model_timer import ModelTimer
from Navik_VLA.evaluation.model_loader import load_model
from Navik_VLA.metrics.performance.latency_meter import LatencyMeter


class SpeedComparison:
    """Times all runs of a :class:`DroidCompareConfig` on one device, interleaved.

    Args:
        config: the comparison.
        episode: where inputs come from.
    """

    def __init__(self, config: DroidCompareConfig, episode: DroidEpisode) -> None:
        self.config, self.episode = config, episode

    def measure(self, device: torch.device) -> dict:
        """Timings and parameter counts, with the machine load before and after."""
        config = self.config
        load_before = os.getloadavg()[0]
        timers, parameters = [], {}
        for run in config.runs:
            model, _ = load_model(run.checkpoint, device)
            parameters[run.name] = sum(p.numel() for p in model.parameters())
            timers.append(ModelTimer(model, self.episode, device, prefix=run.name))
        # 1. Inference first, while the weights are untouched.
        operations = {}
        for timer in timers:
            operations.update(
                timer.inference_operations(
                    config.batch_sizes, config.action_steps, config.frame_steps[0]
                )
            )
        logger.info("timing {} inference operations on {}", len(operations), device)
        stats = LatencyMeter(device, config.repeats).measure(operations)
        # 2. Then training steps, which change the weights (hence a fresh load per device).
        logger.info("timing training steps on {}", device)
        training = {
            f"{t.prefix}/train_step": t.training_operation(config.training_batch_size)
            for t in timers
        }
        stats.update(LatencyMeter(device, config.training_repeats, warmup=2).measure(training))
        return {
            "latency": {name: asdict(value) for name, value in stats.items()},
            "parameters": parameters,
            "load_average": [load_before, os.getloadavg()[0]],
        }
