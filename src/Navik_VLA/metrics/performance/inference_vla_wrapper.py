"""Inference-only NavikVLM wrapper excluding training losses (depth consistency, VGG, SSIM)."""

from __future__ import annotations

import torch
import torch.nn as nn


class InferenceNavikVLMWrapper(nn.Module):
    """Execute strictly the modules used at closed-loop robot inference time.

    Runs vision encoding (+ SpatialLifter / tri-plane projectors), state projection,
    multimodal decoder forward, flow-matching action sampling, and optional
    MeanFlow future-frame generation without training loss branches.
    """

    def __init__(self, model: nn.Module, include_world_model: bool = True) -> None:
        super().__init__()
        self.model = model
        self.include_world_model = include_world_model

    @torch.no_grad()
    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run single-step inference forward + action chunk sampling (and optional DiT rollout)."""
        _, action_hiddens, vis_ctx, queries = self.model(
            images=images,
            input_ids=input_ids,
            attention_mask=attention_mask,
            states=states,
        )
        actions = self.model.sample_actions(action_hiddens)
        if self.include_world_model and getattr(self.model, "meanflow_visual_predictor", None) is not None:
            _ = self.model.predict_visual_future(
                images[:, -1],
                vis_ctx,
                num_frames=self.model.config.num_visual_predict_frames,
                world_video_query_hiddens=queries,
            )
        return actions, action_hiddens
