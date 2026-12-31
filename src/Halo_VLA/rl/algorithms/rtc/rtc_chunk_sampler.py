"""Chunk sampler supporting training-time conditioning and inference-time inpainting."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from Halo_VLA.rl.algorithms.rtc.rtc_config import RTCConfig
from Halo_VLA.rl.algorithms.rtc.rtc_prefix_conditioner import _call_chunk_velocity

MIN_REMAINING = 0.05  # prevents blow-up as t -> 1 during soft-masked guidance


class RTCChunkSampler:
    """Euler ODE sampler for Real-Time Chunking action chunks.

    Supports two modes:
    - ``"training_time"``: zero-overhead conditional Euler ODE keeping committed
      prefix steps fixed while denoising only the postfix.
    - ``"inference_inpaint"``: soft-masked guidance pulling the prefix and overlap
      tail toward the previously planned chunk with exponentially decaying weights.
    """

    def __init__(
        self,
        chunk_size: int = 16,
        num_flow_steps: int = 8,
        soft_mask_decay: float = 1.0,
        guidance_weight: float = 0.5,
        mode: Literal["training_time", "inference_inpaint"] = "training_time",
    ) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}.")
        if num_flow_steps <= 0:
            raise ValueError(f"num_flow_steps must be > 0, got {num_flow_steps}.")
        if soft_mask_decay <= 0.0:
            raise ValueError(f"soft_mask_decay must be > 0, got {soft_mask_decay}.")
        if guidance_weight < 0.0:
            raise ValueError(f"guidance_weight must be >= 0, got {guidance_weight}.")
        if mode not in ("training_time", "inference_inpaint"):
            raise ValueError(
                f"Unknown RTC mode {mode!r}; expected 'training_time' or 'inference_inpaint'."
            )
        self.chunk_size = int(chunk_size)
        self.num_flow_steps = int(num_flow_steps)
        self.soft_mask_decay = float(soft_mask_decay)
        self.guidance_weight = float(guidance_weight)
        self.mode = mode

    @classmethod
    def from_config(cls, config: RTCConfig) -> RTCChunkSampler:
        """Build a sampler directly from an :class:`RTCConfig`."""
        return cls(
            chunk_size=config.chunk_size,
            num_flow_steps=config.num_flow_steps,
            soft_mask_decay=config.soft_mask_decay,
            guidance_weight=config.guidance_weight,
            mode=config.mode,
        )

    def build_soft_mask(
        self,
        overlap_len: int,
        delay_steps: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build decaying soft guidance mask ``[1, H, 1]`` over the overlap window."""
        steps = torch.arange(self.chunk_size, device=device, dtype=dtype)  # [H]
        weights = torch.zeros(self.chunk_size, device=device, dtype=dtype)  # [H]
        if overlap_len > 0:
            clamped_delay = max(0, min(delay_steps, overlap_len))
            weights[:clamped_delay] = 1.0
            if overlap_len > clamped_delay:
                offsets = steps[clamped_delay:overlap_len] - clamped_delay + 1.0
                weights[clamped_delay:overlap_len] = torch.exp(-self.soft_mask_decay * offsets)
        return weights.reshape(1, self.chunk_size, 1)  # [1, H, 1]

    def _pad_prefix(
        self,
        prefix_actions: torch.Tensor,
        batch_size: int,
        act_dim: int,
    ) -> tuple[torch.Tensor, int]:
        """Pad ``prefix_actions [B, L, A]`` to ``[B, H, A]`` and return ``(padded, L)``."""
        if prefix_actions.ndim != 3:
            raise ValueError(
                f"prefix_actions must be 3-D [B, L, A], got {tuple(prefix_actions.shape)}."
            )
        if prefix_actions.shape[0] != batch_size or prefix_actions.shape[2] != act_dim:
            raise ValueError(
                f"prefix_actions shape {tuple(prefix_actions.shape)} incompatible "
                f"with (B={batch_size}, A={act_dim})."
            )
        overlap_len = min(prefix_actions.shape[1], self.chunk_size)
        padded = torch.zeros(
            (batch_size, self.chunk_size, act_dim),
            device=prefix_actions.device,
            dtype=prefix_actions.dtype,
        )  # [B, H, A]
        padded[:, :overlap_len, :] = prefix_actions[:, :overlap_len, :]  # [B, H, A]
        return padded, overlap_len

    def sample(
        self,
        actor: nn.Module,
        obs: torch.Tensor,
        action_dim: int,
        prefix_actions: torch.Tensor | None = None,
        delay_steps: int = 0,
        mode: Literal["training_time", "inference_inpaint"] | None = None,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Integrate the Euler ODE from ``t = 0`` to ``t = 1`` for chunk ``[B, H, A]``."""
        active_mode = self.mode if mode is None else mode
        if active_mode not in ("training_time", "inference_inpaint"):
            raise ValueError(f"Unknown RTC mode {active_mode!r}.")
        if delay_steps < 0 or delay_steps >= self.chunk_size:
            raise ValueError(
                f"delay_steps must be in [0, {self.chunk_size - 1}], got {delay_steps}."
            )
        bsz = obs.shape[0]
        if noise is None:
            x = torch.randn(
                (bsz, self.chunk_size, action_dim), device=obs.device, dtype=obs.dtype
            )  # [B, H, A]
        else:
            x = noise.clone()  # [B, H, A]
        if x.shape != (bsz, self.chunk_size, action_dim):
            raise ValueError(
                f"noise must have shape ({bsz}, {self.chunk_size}, {action_dim}), "
                f"got {tuple(x.shape)}."
            )

        has_prefix = prefix_actions is not None and prefix_actions.shape[1] > 0
        if has_prefix:
            assert prefix_actions is not None
            prefix_pad, overlap_len = self._pad_prefix(prefix_actions, bsz, action_dim)  # [B, H, A]
            hard_steps = min(delay_steps, overlap_len)
            hard_mask = torch.zeros((1, self.chunk_size, 1), device=obs.device, dtype=x.dtype)  # [1, H, 1]
            hard_mask[:, :hard_steps, :] = 1.0
            soft_mask = self.build_soft_mask(overlap_len, hard_steps, obs.device, x.dtype)  # [1, H, 1]
            x = hard_mask * prefix_pad + (1.0 - hard_mask) * x  # [B, H, A]
        else:
            prefix_pad = torch.zeros_like(x)  # [B, H, A]
            hard_mask = torch.zeros((1, self.chunk_size, 1), device=obs.device, dtype=x.dtype)  # [1, H, 1]
            soft_mask = hard_mask  # [1, H, 1]

        dt = 1.0 / self.num_flow_steps
        for step_idx in range(self.num_flow_steps):
            t_val = step_idx * dt
            t = torch.full((bsz,), t_val, device=obs.device, dtype=x.dtype)  # [B]
            vel = _call_chunk_velocity(actor, x, t, obs)  # [B, H, A]
            if active_mode == "inference_inpaint" and has_prefix and self.guidance_weight > 0.0:
                remaining = max(1.0 - t_val, MIN_REMAINING)
                v_guide = (prefix_pad - x) / remaining  # [B, H, A]
                vel = vel + self.guidance_weight * soft_mask * (v_guide - vel)  # [B, H, A]
            x = x + vel * dt  # [B, H, A]
            if has_prefix:
                x = hard_mask * prefix_pad + (1.0 - hard_mask) * x  # [B, H, A]
        return x  # [B, H, A]
