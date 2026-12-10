"""Rolls the frame predictor forward and keeps every MeanFlow step, for the animation."""

from __future__ import annotations

import torch


@torch.no_grad()
def sample_frames_with_steps(
    predictor,
    context_embedding: torch.Tensor,
    context_frame: torch.Tensor,
    num_frames: int,
    num_steps: int | None = None,
    queries: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """The same roll-out as ``HaloVLM.predict_visual_future``, keeping every intermediate picture.

    Args:
        predictor: the model's ``meanflow_visual_predictor``.
        context_embedding: visual context from the model's forward pass, ``[B, D]``.
        context_frame: the newest observed frame, ``[B, 3, H, W]``; each prediction anchors the next.
        num_frames: frames to predict.
        num_steps: MeanFlow steps per frame; the model's setting when ``None``.
        queries: ``<halo_world_video>`` states, ``[B, n, D]``.

    Returns:
        ``num_steps + 1`` tensors ``[B, num_frames, 3, H, W]``: the noise, then after each step.
    """
    steps = num_steps or predictor.config.dit_num_sample_steps
    previous = context_frame  # [B, 3, H, W]
    paths = []
    for index in range(min(num_frames, predictor.num_predict_frames)):
        # 1. Condition on the decoder's query for this frame, the frame number and the previous frame.
        query = None
        if queries is not None and index < queries.size(1):
            query = queries[:, index : index + 1]
        condition = predictor._create_all_frame_contexts(
            context_embedding, 1, query, frame_offset=index, context_frames=previous
        )  # [B, D]
        # 2. MeanFlow from noise, keeping the picture after every step.
        #    A geometry model denoises RGB plus depth and normals together, so the noise has all
        #    channels; the animation draws the RGB ones and the next frame is anchored on them too.
        channels = predictor.rgb_channels + predictor.geometry_channels
        noise = torch.randn(previous.size(0), channels, *previous.shape[-2:], device=previous.device, dtype=previous.dtype)
        path = predictor.mean_flow.trajectory(predictor.velocity_fn(condition), noise, steps)
        paths.append([(r, state[:, : predictor.rgb_channels]) for r, state in path])
        previous = paths[-1][-1][1]  # [B, 3, H, W]
    return [torch.stack([path[step][1] for path in paths], dim=1).cpu() for step in range(steps + 1)]
