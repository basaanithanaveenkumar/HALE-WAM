"""Samples every arm at every step count from shared noise and scores the pictures."""

from __future__ import annotations

import numpy as np
import torch
from loguru import logger

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.visualization.showcase.image_conversion import to_rgb
from Navik_VLA.visualization.stepcompare.frame_step_sampler import FrameStepSampler
from Navik_VLA.visualization.stepcompare.image_metrics import ImageMetrics
from Navik_VLA.visualization.stepstudy.study_arm import SAMPLERS, StudyArm
from Navik_VLA.visualization.stepstudy.study_result import StudyResult


class StepStudyRunner:
    """Runs a study.

    Args:
        arms: the lines to compare.
        steps: step counts, ascending.
        seeds: how many noise draws per moment; every arm and step count sees the same ones.
        reference_steps: steps of each arm's own converged sample, above every entry of ``steps``.
        device: where the noise is made.

    Raises:
        NavikVLAConfigError: for an unknown sampler or step counts that reach ``reference_steps``.
    """

    def __init__(self, arms: list[StudyArm], steps: tuple[int, ...], seeds: int, reference_steps: int,
                 device: torch.device) -> None:
        if any(arm.sampler not in SAMPLERS for arm in arms):
            raise NavikVLAConfigError(f"sampler must be one of {SAMPLERS}")
        if steps[-1] >= reference_steps:
            raise NavikVLAConfigError("every step count must be below reference_steps")
        self.arms, self.steps, self.seeds = arms, steps, seeds
        self.reference_steps, self.device = reference_steps, device

    @torch.no_grad()
    def run(self, batches: list[dict]) -> StudyResult:
        """Score every moment of ``batches`` (each a collated batch of one moment)."""
        frames = batches[0]["future_frames"].shape[1]
        shape = (len(self.arms), len(self.steps), len(batches), frames, self.seeds)
        truth_db, self_db = np.zeros(shape), np.zeros(shape)
        for m, batch in enumerate(batches):
            truth = [to_rgb(batch["future_frames"][0, f]) for f in range(frames)]
            velocities = [arm.velocity_for(batch) for arm in self.arms]
            for k in range(self.seeds):
                # One noise per (moment, seed), shared by every arm and step count.
                generator = torch.Generator().manual_seed(1000 * k + m)
                noise = torch.randn(batch["future_frames"][0].shape, generator=generator).to(self.device)  # [F, 3, H, W]
                for a, (arm, velocity) in enumerate(zip(self.arms, velocities)):
                    sample = self._sampler(arm)
                    reference = [to_rgb(x) for x in sample(velocity, noise, self.reference_steps)]
                    for s, steps in enumerate(self.steps):
                        pictures = [to_rgb(x) for x in sample(velocity, noise, steps)]
                        for f in range(frames):
                            truth_db[a, s, m, f, k] = ImageMetrics.psnr(pictures[f], truth[f])
                            self_db[a, s, m, f, k] = ImageMetrics.psnr(pictures[f], reference[f])
            logger.info("moment {}/{} scored", m + 1, len(batches))
        return StudyResult([arm.label for arm in self.arms], self.steps, truth_db, self_db, self.reference_steps)

    @staticmethod
    def _sampler(arm: StudyArm):
        return FrameStepSampler.flow_matching if arm.sampler == "flow_matching" else FrameStepSampler.mean_flow
