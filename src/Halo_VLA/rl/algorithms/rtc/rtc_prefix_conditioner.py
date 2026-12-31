"""Training-time prefix conditioning for Real-Time Chunking (RTC)."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from Halo_VLA.rl.algorithms.rtc.rtc_config import RTCConfig


def _call_chunk_velocity(
    actor: nn.Module,
    x_t: torch.Tensor,
    t: torch.Tensor,
    obs: torch.Tensor,
) -> torch.Tensor:
    """Invoke ``actor.velocity`` and reshape flat outputs to ``[B, H, A]``."""
    bsz, horizon, act_dim = x_t.shape
    vel = actor.velocity(x_t, t, obs)  # [B, H, A] or [B, H*A]
    if vel.ndim == 2:
        vel = vel.reshape(bsz, horizon, act_dim)  # [B, H, A]
    if vel.shape != x_t.shape:
        raise ValueError(
            f"Actor velocity shape {tuple(vel.shape)} does not match x_t {tuple(x_t.shape)}."
        )
    return vel  # [B, H, A]


class RTCPrefixConditioner:
    """Simulates inference delay during flow-matching training via prefix masking.

    For each sample in a batch, draws delay ``d ~ U[min_prefix_steps, max_prefix_steps]``
    (dropping to ``d = 0`` with probability ``prefix_dropout``). Committed prefix steps
    ``i < d`` remain clean (``x_t = x_1``), while postfix steps ``i >= d`` follow the
    linear conditional flow path ``x_t = (1 - t) * eps + t * x_1``.
    """

    def __init__(
        self,
        chunk_size: int = 16,
        min_prefix_steps: int = 0,
        max_prefix_steps: int = 6,
        prefix_dropout: float = 0.1,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}.")
        if min_prefix_steps < 0 or max_prefix_steps < min_prefix_steps:
            raise ValueError(
                f"Expected 0 <= min_prefix_steps <= max_prefix_steps, "
                f"got min={min_prefix_steps}, max={max_prefix_steps}."
            )
        if max_prefix_steps >= chunk_size:
            raise ValueError(
                f"max_prefix_steps ({max_prefix_steps}) must be < chunk_size ({chunk_size})."
            )
        if not 0.0 <= prefix_dropout <= 1.0:
            raise ValueError(f"prefix_dropout must be in [0, 1], got {prefix_dropout}.")
        self.chunk_size = int(chunk_size)
        self.min_prefix_steps = int(min_prefix_steps)
        self.max_prefix_steps = int(max_prefix_steps)
        self.prefix_dropout = float(prefix_dropout)

    @classmethod
    def from_config(cls, config: RTCConfig) -> RTCPrefixConditioner:
        """Build a conditioner directly from an :class:`RTCConfig`."""
        return cls(
            chunk_size=config.chunk_size,
            min_prefix_steps=config.min_prefix_steps,
            max_prefix_steps=config.max_prefix_steps,
            prefix_dropout=config.prefix_dropout,
        )

    def sample_prefix_lengths(
        self,
        batch_size: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample integer committed prefix lengths ``[B]`` with optional dropout to 0."""
        high = self.max_prefix_steps + 1
        lens = torch.randint(
            self.min_prefix_steps, high, (batch_size,), device=device, generator=generator
        )  # [B]
        if self.prefix_dropout > 0.0:
            keep_prob = 1.0 - self.prefix_dropout
            drop = torch.rand((batch_size,), device=device, generator=generator) >= keep_prob  # [B]
            lens = torch.where(drop, torch.zeros_like(lens), lens)  # [B]
        return lens  # [B]

    def build_masks(
        self,
        prefix_lens: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(prefix_mask, postfix_mask)`` each of shape ``[B, H, 1]``."""
        steps = torch.arange(self.chunk_size, device=prefix_lens.device).unsqueeze(0)  # [1, H]
        is_prefix = steps < prefix_lens.unsqueeze(1)  # [B, H]
        prefix_mask = is_prefix.unsqueeze(-1).to(dtype=dtype)  # [B, H, 1]
        postfix_mask = 1.0 - prefix_mask  # [B, H, 1]
        return prefix_mask, postfix_mask

    def prepare_batch(
        self,
        x_1: torch.Tensor,
        eps: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        prefix_lens: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Construct clean-prefix / noisy-postfix interpolant ``x_t`` and velocity target."""
        if x_1.ndim != 3 or x_1.shape[1] != self.chunk_size:
            raise ValueError(
                f"x_1 must have shape [B, {self.chunk_size}, A], got {tuple(x_1.shape)}."
            )
        bsz = x_1.shape[0]
        if prefix_lens is None:
            prefix_lens = self.sample_prefix_lengths(bsz, x_1.device, generator=generator)  # [B]
        if prefix_lens.shape != (bsz,):
            raise ValueError(f"prefix_lens must have shape ({bsz},), got {tuple(prefix_lens.shape)}.")
        if eps is None:
            eps = torch.randn(x_1.shape, device=x_1.device, dtype=x_1.dtype, generator=generator)  # [B, H, A]
        if t is None:
            t = torch.rand((bsz,), device=x_1.device, dtype=x_1.dtype, generator=generator)  # [B]

        prefix_mask, postfix_mask = self.build_masks(prefix_lens, x_1.dtype)  # [B, H, 1]
        t_view = t.reshape(bsz, 1, 1)  # [B, 1, 1]
        x_t_post = (1.0 - t_view) * eps + t_view * x_1  # [B, H, A]
        x_t = prefix_mask * x_1 + postfix_mask * x_t_post  # [B, H, A]
        target_vel = x_1 - eps  # [B, H, A]
        return {
            "x_t": x_t,
            "t": t,
            "target_vel": target_vel,
            "prefix_lens": prefix_lens,
            "prefix_mask": prefix_mask,
            "postfix_mask": postfix_mask,
        }

    def compute_loss(
        self,
        actor: nn.Module,
        obs: torch.Tensor,
        x_1: torch.Tensor,
        eps: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        prefix_lens: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Compute masked postfix Conditional Flow Matching MSE loss."""
        batch = self.prepare_batch(x_1, eps=eps, t=t, prefix_lens=prefix_lens, generator=generator)
        pred_vel = _call_chunk_velocity(actor, batch["x_t"], batch["t"], obs)  # [B, H, A]
        sq_err = (pred_vel - batch["target_vel"]).pow(2)  # [B, H, A]
        masked_err = sq_err * batch["postfix_mask"]  # [B, H, A]
        denom = (batch["postfix_mask"].sum() * x_1.shape[-1]).clamp_min(1.0)
        loss = masked_err.sum() / denom  # []
        return {
            "loss": loss,
            "prefix_lens": batch["prefix_lens"],
            "x_t": batch["x_t"],
            "target_vel": batch["target_vel"],
            "postfix_mask": batch["postfix_mask"],
        }
