"""Turns a checkpoint's model into the velocity function of a dataset moment."""

from __future__ import annotations

import torch

from Halo_VLA.models.halo_vla import HaloVLM
from Halo_VLA.models.visual_prediction.mean_flow import VelocityFn
from Halo_VLA.models.visual_prediction.observed_frame import last_observed_frame
from Halo_VLA.visualization.showcase.prediction_collector import ASSISTANT_PREFIX


class ModelConditioner:
    """Conditions the frame predictor the way training does.

    Frame ``f`` is conditioned on the recorded frame before it (the last observed one for ``f = 0``),
    so a sample measures the sampler and not the drift of a roll-out.

    Args:
        model: a model in eval mode with a world model.
        tokenizer: the dataset's tokenizer.
        device: where the model lives.
    """

    def __init__(self, model: HaloVLM, tokenizer, device: torch.device) -> None:
        self.model, self.tokenizer, self.device = model, tokenizer, device

    @torch.no_grad()
    def velocity_for(self, batch: dict) -> VelocityFn:
        """``u(z, r, t)`` for the ``F`` future frames of ``batch`` (a batch of one moment)."""
        predictor = self.model.meanflow_visual_predictor
        # 1. The prompt up to the answer, as in the animation.
        full = self.tokenizer.decode(batch["input_ids"][0].tolist(), skip_special_tokens=False)
        prompt = full[: full.rfind(ASSISTANT_PREFIX) + len(ASSISTANT_PREFIX)]
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        images = batch["images"][:1].to(self.device)  # [1, T, 3, H, W]
        image_mask = batch["image_mask"][:1].to(self.device)  # [1, T]
        _, _, embedding, queries = self.model(
            images=images, input_ids=encoded["input_ids"].to(self.device),
            attention_mask=encoded["attention_mask"].to(self.device),
            states=batch["states"][:1].to(self.device), image_mask=image_mask,
        )
        # 2. Previous recorded frame of every future frame.
        future = batch["future_frames"][:1].to(self.device)  # [1, F, 3, H, W]
        previous = torch.cat([last_observed_frame(images, image_mask).unsqueeze(1), future[:, :-1]], dim=1)
        # 3. One condition per frame: [F, D].
        condition = predictor._create_all_frame_contexts(
            embedding, future.shape[1], queries, context_frames=previous
        )
        return predictor.velocity_fn(condition)
