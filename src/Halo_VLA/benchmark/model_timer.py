"""Speed of a trained model: latency of each part, inference and training throughput."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from Halo_VLA.benchmark.droid_episode import DroidEpisode
from Halo_VLA.models.halo_vla import HaloVLM
from Halo_VLA.training.training_step import HaloVLATrainingStep


class ModelTimer:
    """Builds the operations a :class:`~Halo_VLA.benchmark.latency_meter.LatencyMeter` times.

    Args:
        model: the model, already on ``device``.
        episode: where inputs come from.
        device: where it runs.
        prefix: put in front of every operation name, to tell models apart.
    """

    def __init__(
        self, model: HaloVLM, episode: DroidEpisode, device: torch.device, prefix: str = ""
    ) -> None:
        self.model, self.episode, self.device, self.prefix = model, episode, device, prefix

    def _forward(self, batch: dict):
        return self.model(
            images=batch["images"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            states=batch["states"],
            image_mask=batch.get("image_mask"),
        )

    def inference_operations(
        self, batch_sizes: Sequence[int], action_steps: Sequence[int], frame_steps: int
    ) -> dict:
        """Forward pass, action head and frame head at batch 1; forward + actions per batch size."""
        self.model.eval()
        one = self.episode.batch([0], self.device)
        with torch.no_grad():
            _, hiddens, context, queries = self._forward(one)
        frames = one["future_frames"].size(1)

        def quiet(function):
            def run():
                with torch.no_grad():
                    return function()

            return run

        operations = {f"{self.prefix}/backbone": quiet(lambda: self._forward(one))}
        for steps in action_steps:
            operations[f"{self.prefix}/actions_{steps}"] = quiet(
                lambda steps=steps: self.model.sample_actions(hiddens, num_steps=steps)
            )
        operations[f"{self.prefix}/frames"] = quiet(
            lambda: self.model.predict_visual_future(
                one["images"],
                context,
                num_frames=frames,
                world_video_query_hiddens=queries,
                num_ode_steps=frame_steps,
                image_mask=one.get("image_mask"),
            )
        )
        for size in batch_sizes:
            batch = self.episode.batch(list(range(size)), self.device)
            operations[f"{self.prefix}/policy_batch_{size}"] = quiet(
                lambda batch=batch: self.model.sample_actions(self._forward(batch)[1])
            )
        return operations

    def training_operation(self, batch_size: int):
        """One full optimiser step on a fixed batch, with the run's loss weights."""
        args, config = self.episode.args, self.model.config
        step = HaloVLATrainingStep(
            self.model,
            action_loss_weight=args.action_loss_weight,
            visual_loss_weight=config.visual_loss_weight,
            perceptual_weight=args.perceptual_weight,
            ssim_weight=args.ssim_weight,
            temporal_weight=args.temporal_weight,
        )
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-8)
        batch = self.episode.batch(list(range(batch_size)), self.device)

        def run():
            self.model.train()
            optimizer.zero_grad()
            step(batch).total.backward()
            optimizer.step()

        return run
