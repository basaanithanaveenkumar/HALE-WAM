"""Real-Time Chunking (RTC) policy wrapper registered under ``"rtc"``."""

from __future__ import annotations

from typing import Any, Literal

import torch
from torch import nn

from Halo_VLA.rl.algorithms.rtc.rtc_chunk_sampler import RTCChunkSampler
from Halo_VLA.rl.algorithms.rtc.rtc_config import RTCConfig
from Halo_VLA.rl.algorithms.rtc.rtc_prefix_conditioner import RTCPrefixConditioner
from Halo_VLA.rl.registry import ALGORITHMS


class RTCPolicy(nn.Module):
    """Wraps a chunk velocity actor with RTC prefix conditioning and replanning state.

    Expects ``actor.velocity(x_t [B, H, A], t [B], obs [B, O])`` returning either
    ``[B, H, A]`` or flattened ``[B, H * A]``.
    """

    def __init__(
        self,
        actor: nn.Module,
        config: RTCConfig | None = None,
        action_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.actor = actor
        self.config = config if config is not None else RTCConfig()
        self.chunk_size = int(self.config.chunk_size)
        inferred_act_dim = action_dim if action_dim is not None else getattr(actor, "action_dim", None)
        if inferred_act_dim is None:
            flat_dim = getattr(actor, "act_dim", None) or getattr(actor, "action_dim_flat", None)
            if flat_dim is None:
                raise ValueError(
                    "Could not infer per-step action_dim from actor; pass action_dim explicitly."
                )
            if int(flat_dim) % self.chunk_size != 0:
                raise ValueError(
                    f"Actor flat action dim ({flat_dim}) is not divisible by "
                    f"chunk_size ({self.chunk_size})."
                )
            inferred_act_dim = int(flat_dim) // self.chunk_size
        if int(inferred_act_dim) <= 0:
            raise ValueError(f"action_dim must be > 0, got {inferred_act_dim}.")
        self.action_dim = int(inferred_act_dim)
        self.conditioner = RTCPrefixConditioner.from_config(self.config)
        self.sampler = RTCChunkSampler.from_config(self.config)
        self._prefix_buffer: torch.Tensor | None = None

    def reset_prefix(self) -> None:
        """Clear the committed action prefix buffer between episodes."""
        self._prefix_buffer = None

    def plan_chunk(
        self,
        obs: torch.Tensor,
        prefix_actions: torch.Tensor | None = None,
        delay_steps: int | None = None,
        mode: Literal["training_time", "inference_inpaint"] | None = None,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Plan the next action chunk ``[B, H, A]`` conditioned on committed prefix actions."""
        if obs.ndim < 2:
            raise ValueError(f"obs must have at least 2 dims [B, ...], got {tuple(obs.shape)}.")
        active_delay = self.config.min_prefix_steps if delay_steps is None else int(delay_steps)
        if prefix_actions is None and self._prefix_buffer is not None and active_delay > 0:
            if self._prefix_buffer.shape[0] == obs.shape[0]:
                prefix_actions = self._prefix_buffer.to(device=obs.device, dtype=obs.dtype)  # [B, L, A]
        chunk = self.sampler.sample(
            actor=self.actor,
            obs=obs,
            action_dim=self.action_dim,
            prefix_actions=prefix_actions,
            delay_steps=active_delay,
            mode=mode,
            noise=noise,
        )  # [B, H, A]
        self._prefix_buffer = chunk.detach()  # [B, H, A]
        return chunk  # [B, H, A]

    def compute_loss(
        self,
        obs: torch.Tensor,
        target_chunk: torch.Tensor,
        eps: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        prefix_lens: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Compute masked postfix CFM loss for training-time action conditioning."""
        return self.conditioner.compute_loss(
            actor=self.actor,
            obs=obs,
            x_1=target_chunk,
            eps=eps,
            t=t,
            prefix_lens=prefix_lens,
            generator=generator,
        )

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Delegate velocity evaluation to the wrapped chunk actor."""
        return self.actor.velocity(x_t, t, obs)

    def forward(
        self,
        obs: torch.Tensor,
        prefix_actions: torch.Tensor | None = None,
        delay_steps: int | None = None,
    ) -> torch.Tensor:
        """Plan an action chunk ``[B, H, A]`` via :meth:`plan_chunk`."""
        return self.plan_chunk(obs, prefix_actions=prefix_actions, delay_steps=delay_steps)

    @staticmethod
    def boundary_jerk(
        prev_chunk: torch.Tensor,
        next_chunk: torch.Tensor,
        delay_steps: int,
    ) -> torch.Tensor:
        """Compute L2 action discontinuity/jerk diagnostic at the chunk handoff boundary.

        Compares the stitched trajectory across ``delay_steps``: if ``delay_steps >= 1``,
        measures the L2 norm of the jump ``next_chunk[:, d] - prev_chunk[:, d]`` and
        the discrete acceleration across the seam when neighboring steps exist.
        """
        if prev_chunk.shape != next_chunk.shape or prev_chunk.ndim != 3:
            raise ValueError(
                f"prev_chunk and next_chunk must be matching 3-D [B, H, A] tensors, "
                f"got {tuple(prev_chunk.shape)} and {tuple(next_chunk.shape)}."
            )
        horizon = prev_chunk.shape[1]
        if delay_steps < 1 or delay_steps >= horizon:
            raise ValueError(
                f"delay_steps must be in [1, {horizon - 1}] for boundary_jerk, got {delay_steps}."
            )
        stitched = torch.cat(
            [prev_chunk[:, :delay_steps, :], next_chunk[:, delay_steps:, :]], dim=1
        )  # [B, H, A]
        if horizon >= 3 and delay_steps < horizon - 1:
            second_diff = (
                stitched[:, delay_steps + 1, :]
                - 2.0 * stitched[:, delay_steps, :]
                + stitched[:, delay_steps - 1, :]
            )  # [B, A]
            return second_diff.norm(dim=-1).mean()  # []
        first_diff = stitched[:, delay_steps, :] - stitched[:, delay_steps - 1, :]  # [B, A]
        return first_diff.norm(dim=-1).mean()  # []


if "rtc" not in ALGORITHMS:
    ALGORITHMS.add("rtc", RTCPolicy)
