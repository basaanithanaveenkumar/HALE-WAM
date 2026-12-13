"""Samples one frame of one dataset sample with both methods at every step count."""

from __future__ import annotations

import torch
from loguru import logger

from Halo_VLA.models.halo_vla import HaloVLM
from Halo_VLA.models.visual_prediction.observed_frame import last_observed_frame
from Halo_VLA.visualization.showcase.image_conversion import to_rgb
from Halo_VLA.visualization.showcase.prediction_collector import ASSISTANT_PREFIX
from Halo_VLA.visualization.stepcompare.frame_step_sampler import FrameStepSampler
from Halo_VLA.visualization.stepcompare.image_metrics import ImageMetrics
from Halo_VLA.visualization.stepcompare.step_sweep import StepSweep
from Halo_VLA.visualization.text_generation import readable_answer


class StepSweepCollector:
    """Turns a dataset batch into a :class:`StepSweep`.

    Args:
        model: a model in eval mode with a world model.
        tokenizer: the dataset's tokenizer.
        device: where the model lives.
        steps: step counts to compare, ascending.
        reference_steps: flow-matching steps of the converged reference; above every entry of ``steps``.
        seed: seed of the starting noise, shared by every method and step count.
    """

    def __init__(self, model: HaloVLM, tokenizer, device: torch.device, steps: tuple[int, ...],
                 reference_steps: int, seed: int = 0) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.steps = steps
        self.reference_steps = reference_steps
        self.seed = seed

    @torch.no_grad()
    def collect(self, batch: dict, index: int = 0) -> StepSweep:
        """The next frame of ``batch[index]``, sampled every way."""
        predictor = self.model.meanflow_visual_predictor
        # 1. The same conditioning the model uses when it predicts the future (prompt cut at the answer).
        full = self.tokenizer.decode(batch["input_ids"][index].tolist(), skip_special_tokens=False)
        prompt = full[: full.rfind(ASSISTANT_PREFIX) + len(ASSISTANT_PREFIX)]
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        images = batch["images"][index : index + 1].to(self.device)  # [1, T, 3, H, W]
        image_mask = batch["image_mask"][index : index + 1].to(self.device)  # [1, T]
        _, _, context_embedding, queries = self.model(
            images=images, input_ids=encoded["input_ids"].to(self.device),
            attention_mask=encoded["attention_mask"].to(self.device),
            states=batch["states"][index : index + 1].to(self.device), image_mask=image_mask,
        )
        observed = last_observed_frame(images, image_mask)  # [1, 3, H, W]
        query = queries[:, :1] if queries is not None and queries.size(1) > 0 else None
        condition = predictor._create_all_frame_contexts(
            context_embedding, 1, query, frame_offset=0, context_frames=observed
        )  # [1, D]
        velocity = predictor.velocity_fn(condition)

        # 2. One noise for everything, so the only difference between two pictures is the sampler.
        generator = torch.Generator().manual_seed(self.seed)
        noise = torch.randn(observed.shape, generator=generator).to(self.device)  # [1, 3, H, W]

        # 3. Converged reference, then both methods at every step count.
        reference = to_rgb(FrameStepSampler.flow_matching(velocity, noise, self.reference_steps)[0])
        flow, mean = [], []
        for steps in self.steps:
            flow.append(to_rgb(FrameStepSampler.flow_matching(velocity, noise, steps)[0]))
            mean.append(to_rgb(FrameStepSampler.mean_flow(velocity, noise, steps)[0]))
            logger.info("{:>3d} steps: PSNR vs reference  flow matching {:.1f} dB  MeanFlow {:.1f} dB",
                        steps, ImageMetrics.psnr(flow[-1], reference), ImageMetrics.psnr(mean[-1], reference))

        question = readable_answer(
            prompt.split("<|im_start|>user\n")[-1].split("<|im_end|>")[0].replace("<image>", "").replace("<state>", "")
        )
        if "Task:" in question:
            question = question.split("Task:")[-1].split("\n")[0].strip()
        return StepSweep(
            instruction=question,
            steps=self.steps,
            observed=to_rgb(observed[0]),
            truth=to_rgb(batch["future_frames"][index, 0]),
            reference=reference,
            reference_steps=self.reference_steps,
            flow_matching=flow,
            mean_flow=mean,
            psnr_flow_matching=[ImageMetrics.psnr(p, reference) for p in flow],
            psnr_mean_flow=[ImageMetrics.psnr(p, reference) for p in mean],
        )
