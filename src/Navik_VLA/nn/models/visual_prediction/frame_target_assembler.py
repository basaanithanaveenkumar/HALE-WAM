"""Assemble stacked world-model target tensors and sliding context-embedding windows."""

from __future__ import annotations

import torch

from Navik_VLA.core.exceptions import ModelInputError
from Navik_VLA.nn.models.visual_prediction.world_model_targets import WorldModelTargets


def assemble_world_targets(
    targets_spec: WorldModelTargets,
    *,
    future_rgb: torch.Tensor,
    num_frames: int,
    future_geometry: torch.Tensor | None = None,
    geometry_valid: torch.Tensor | None = None,
    future_optical_flow: torch.Tensor | None = None,
    future_depth_residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Stack enabled modalities (RGB, depth, depth_residual, normal, optical_flow) along channel axis.

    Args:
        targets_spec: configured target modalities and channel layout.
        future_rgb: ``[B, F, 3, H, W]`` target RGB frames.
        num_frames: number of frames to slice from the sequence.
        future_geometry: optional ``[B, F, 4|6, H, W]`` teacher log-depth and normals.
        geometry_valid: optional ``[B, F, 1, H, W]`` validity mask for geometry/flow.
        future_optical_flow: optional ``[B, F, 2, H, W]`` target optical flow.
        future_depth_residual: optional ``[B, F, 1, H, W]`` precomputed log-depth residual
            ``enc_depth(t+k) - enc_depth(t)``.

    Returns:
        ``(stacked_targets [B, num_frames, C, H, W], geometry_valid_or_none)``.

    Raises:
        ModelInputError: if surface geometry is enabled but ``future_geometry`` or
            ``geometry_valid`` is missing.
    """
    parts = [future_rgb[:, :num_frames]] if targets_spec.has_rgb else []

    if targets_spec.has_depth:
        if future_geometry is None or geometry_valid is None:
            raise ModelInputError(
                f"this world model predicts {list(targets_spec.spatial_surface_targets)}; "
                "the batch has no future_geometry"
            )
        parts.append(future_geometry[:, :num_frames, 0:1])

    if targets_spec.has_depth_residual:
        if future_depth_residual is not None:
            parts.append(future_depth_residual[:, :num_frames, :1])
        elif future_geometry is not None and future_geometry.size(2) >= 7:
            parts.append(future_geometry[:, :num_frames, 6:7])
        else:
            parts.append(torch.zeros_like(future_rgb[:, :num_frames, :1]))

    if targets_spec.has_normal:
        if future_geometry is None or geometry_valid is None:
            raise ModelInputError(
                f"this world model predicts {list(targets_spec.spatial_surface_targets)}; "
                "the batch has no future_geometry"
            )
        parts.append(future_geometry[:, :num_frames, 1:4])

    if targets_spec.has_optical_flow:
        if future_optical_flow is not None:
            parts.append(future_optical_flow[:, :num_frames])
        elif future_geometry is not None and future_geometry.size(2) >= 6:
            parts.append(future_geometry[:, :num_frames, 4:6])
        else:
            parts.append(torch.zeros_like(future_rgb[:, :num_frames, :2]))

    if targets_spec.channels - targets_spec.rgb_channels > 0 and geometry_valid is None:
        geometry_valid = torch.ones_like(future_rgb[:, :num_frames, :1])
    elif geometry_valid is not None:
        geometry_valid = geometry_valid[:, :num_frames]

    return torch.cat(parts, dim=2), geometry_valid


def build_sliding_context_windows(
    history_tokens: torch.Tensor,
    future_tokens: torch.Tensor | None,
    *,
    num_frames: int,
    context_window: int,
) -> torch.Tensor:
    """Build a sliding window of the last ``context_window`` frame embeddings per step.

    Args:
        history_tokens: ``[B, W_hist, P, D]`` observed history frame TPV+image embeddings.
        future_tokens: optional ``[B, F_fut, P, D]`` embeddings for ``future_rgb[:, :-1]``.
        num_frames: number of future frames to condition.
        context_window: maximum number of preceding frames in each step's window.

    Returns:
        ``[B, num_frames, context_window * P, D]`` (left-padded with zeros if fewer than
        ``context_window`` preceding frames exist).
    """
    batch_size, hist_count, tokens_per_frame, dim = history_tokens.shape
    timeline = (
        torch.cat([history_tokens, future_tokens], dim=1)
        if future_tokens is not None and future_tokens.size(1) > 0
        else history_tokens
    )
    windows: list[torch.Tensor] = []
    for step_idx in range(num_frames):
        end = min(hist_count + step_idx, timeline.size(1))
        start = max(0, end - context_window)
        window = timeline[:, start:end]  # [B, W_t, P, D]
        if window.size(1) < context_window:
            pad_frames = context_window - window.size(1)
            pad = window.new_zeros(batch_size, pad_frames, tokens_per_frame, dim)
            window = torch.cat([pad, window], dim=1)
        windows.append(window.reshape(batch_size, context_window * tokens_per_frame, dim))
    return torch.stack(windows, dim=1)
