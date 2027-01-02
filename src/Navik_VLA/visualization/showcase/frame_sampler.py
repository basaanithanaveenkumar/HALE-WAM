"""Runs the frame predictor forward and keeps MeanFlow steps for visualization."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from Navik_VLA.data.generation.geometry_encoding import depth_to_display


def _uses_joint_dino(predictor) -> bool:
    """True when the predictor runs joint DINOv2 flow matching (not REPA-only or no-DINO)."""
    if hasattr(predictor, "uses_joint_dino_flow"):
        return bool(predictor.uses_joint_dino_flow)
    return getattr(predictor, "dino_encoder", None) is not None


def _build_prior(
    predictor, condition_tokens: torch.Tensor, num_frames: int, height: int, width: int
) -> torch.Tensor | None:
    if hasattr(predictor, "build_spatial_prior"):
        return predictor.build_spatial_prior(condition_tokens, num_frames, height, width)
    return None


def _sample_batched_trajectories(
    predictor,
    context_embedding: torch.Tensor,
    context_frame: torch.Tensor,
    num_frames: int,
    num_steps: int | None = None,
    queries: torch.Tensor | None = None,
    action_hiddens: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Sample all ``f_count`` future frames together so ``TemporalDiTBlock`` attends across time."""
    steps = num_steps or predictor.config.dit_num_sample_steps
    bsz, _, height, width = context_frame.shape
    f_count = min(max(1, int(num_frames)), predictor.num_predict_frames)
    condition = predictor._create_all_frame_contexts(context_embedding, f_count, queries)
    ctx_tokens = (
        predictor._build_spatial_action_tokens(
            context_embedding, f_count, action_hiddens=action_hiddens
        )
        if hasattr(predictor, "_build_spatial_action_tokens")
        else None
    )
    has_highway = getattr(predictor.dit_rgb, "spatial_highway_embed", None) is not None
    highway_flat = (
        context_frame[:, None]
        .expand(-1, f_count, -1, -1, -1)
        .reshape(bsz * f_count, context_frame.size(1), height, width)
        if has_highway
        else None
    )
    x_prior = _build_prior(predictor, context_embedding, f_count, height, width)
    channels = predictor.rgb_channels + predictor.geometry_channels
    noise = predictor.mean_flow.draw_initial_noise(
        (bsz * f_count, channels, height, width),
        context_frame.device,
        context_frame.dtype,
        x_prior=x_prior,
        prior_std=float(getattr(predictor, "prior_std", 1.0)),
    )
    if _uses_joint_dino(predictor):
        p = predictor.dit_rgb.patch_size
        p_count = (height // p) * (width // p)
        dino_noise = torch.randn(
            bsz * f_count, p_count, predictor.targets.dino_dim, device=context_frame.device, dtype=context_frame.dtype
        )
        path = predictor.mean_flow.trajectory_pair(
            predictor.pair_velocity_fn(
                condition,
                highway_frames=highway_flat,
                context_tokens=ctx_tokens,
                num_frames=f_count,
            ),
            noise,
            dino_noise,
            steps,
        )
    else:
        path = predictor.mean_flow.trajectory(
            predictor.velocity_fn(
                condition,
                highway_frames=highway_flat,
                context_tokens=ctx_tokens,
                num_frames=f_count,
            ),
            noise,
            steps,
        )
    return [state.view(bsz, f_count, channels, height, width) for _, state in path]


@torch.no_grad()
def sample_frames_with_steps(
    predictor,
    context_embedding: torch.Tensor,
    context_frame: torch.Tensor,
    num_frames: int,
    num_steps: int | None = None,
    queries: torch.Tensor | None = None,
    show_depth: bool = False,
    action_hiddens: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Roll out future frames keeping every intermediate MeanFlow step.

    Note: ``highway_frames`` remains fixed to the observed ``context_frame`` (frame ``t``) across
    all predicted frames, matching training in :meth:`RGBFramePredictor.compute_loss`.
    """
    states = _sample_batched_trajectories(
        predictor,
        context_embedding,
        context_frame,
        num_frames,
        num_steps=num_steps,
        queries=queries,
        action_hiddens=action_hiddens,
    )
    return [
        torch.stack([_picture(predictor, st[:, f], show_depth=show_depth).cpu() for f in range(st.size(1))], dim=1)
        for st in states
    ]


@torch.no_grad()
def sample_frames_and_depth_with_steps(
    predictor,
    context_embedding: torch.Tensor,
    context_frame: torch.Tensor,
    num_frames: int,
    num_steps: int | None = None,
    queries: torch.Tensor | None = None,
    action_hiddens: torch.Tensor | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
    """Return separate RGB step paths and colour-coded depth step paths (never squashed together)."""
    states = _sample_batched_trajectories(
        predictor,
        context_embedding,
        context_frame,
        num_frames,
        num_steps=num_steps,
        queries=queries,
        action_hiddens=action_hiddens,
    )
    targets = predictor.targets
    mean, std = predictor.config.img_mean, predictor.config.img_std
    rgb_out = [
        torch.stack([_picture(predictor, st[:, f], show_depth=False).cpu() for f in range(st.size(1))], dim=1)
        for st in states
    ]
    depth_out = (
        [
            torch.stack(
                [depth_to_display(st[:, f, targets.slice("depth")], mean, std).cpu() for f in range(st.size(1))],
                dim=1,
            )
            for st in states
        ]
        if targets.has_depth
        else None
    )
    return rgb_out, depth_out


def _picture(predictor, state: torch.Tensor, *, show_depth: bool = False) -> torch.Tensor:
    """The part of a sampled frame to draw, as a normalised 3-channel picture ``[B, 3, H, W]``."""
    targets = predictor.targets
    mean, std = predictor.config.img_mean, predictor.config.img_std
    if targets.has_rgb:
        rgb = state[:, : predictor.rgb_channels]
        if show_depth and targets.has_depth:
            depth_vis = depth_to_display(state[:, targets.slice("depth")], mean, std).to(rgb.dtype)
            combined = torch.cat([rgb, depth_vis], dim=3)
            return F.interpolate(combined, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        return rgb
    if "depth" in targets.names:
        return depth_to_display(state[:, targets.slice("depth")], mean, std)
    normal = F.normalize(state[:, targets.slice("normal")], dim=1)
    mean_t = torch.tensor(mean, device=state.device)[None, :, None, None]
    std_t = torch.tensor(std, device=state.device)[None, :, None, None]
    return ((normal + 1) / 2 - mean_t) / std_t


@torch.no_grad()
def sample_frames_and_depth(
    predictor,
    context_embedding: torch.Tensor,
    context_frame: torch.Tensor,
    num_frames: int,
    num_steps: int | None = None,
    queries: torch.Tensor | None = None,
    action_hiddens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sample future RGB ``[B, F, 3, H, W]`` and separate colour-coded depth (or ``None``)."""
    rgb_steps, depth_steps = sample_frames_and_depth_with_steps(
        predictor,
        context_embedding,
        context_frame,
        num_frames,
        num_steps=num_steps,
        queries=queries,
        action_hiddens=action_hiddens,
    )
    rgb_out = rgb_steps[-1]
    depth_out = depth_steps[-1] if depth_steps is not None else None
    return rgb_out, depth_out
