"""RL actor wrapping Halo-VLM's pretrained flow-matching action decoder (no separate MLP)."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from Halo_VLA.data.datasets.embodiment_slots import EmbodimentSlots
from Halo_VLA.rl.policy.hale_trunk import HaleTrunk


class FlowActor(nn.Module):
    """Reuses ``trunk.vlm.flow_matching_action_decoder`` as the RL policy head.

    Integrates the flow-matching velocity field to produce the action mean ``[B, act_dim]``
    and pairs it with a learned per-action ``log_std`` for tractable PPO/GRPO log-probabilities.
    """

    def __init__(
        self,
        trunk: HaleTrunk,
        act_dim: int,
        initial_std: float = 0.08,
        num_steps: int | None = None,
    ) -> None:
        super().__init__()
        self.flow_decoder = trunk.vlm.flow_matching_action_decoder
        self.obs_dim = int(trunk.model_config.emb_dim)
        self.act_dim = int(act_dim)
        cfg_steps = int(getattr(trunk.model_config, "flow_num_ode_steps", 12))
        self.num_steps = max(1, int(num_steps)) if num_steps is not None else min(8, max(4, cfg_steps))
        self.log_std = nn.Parameter(torch.full((self.act_dim,), math.log(initial_std)))

    def restore_trainable_adapters(self, pretrained_lora: bool) -> None:
        """Re-enable gradients on ``flow_decoder`` LoRA adapters (or full decoder) after trunk freeze."""
        for name, param in self.flow_decoder.named_parameters():
            if pretrained_lora:
                param.requires_grad_("lora_" in name)
            else:
                param.requires_grad_(True)
        self.log_std.requires_grad_(True)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """``obs [..., feature_dim]`` -> first-step action mean ``[..., act_dim]``."""
        leading = obs.shape[:-1]
        flat_obs = obs.reshape(-1, obs.shape[-1])
        cond = flat_obs[:, : self.obs_dim].to(next(self.flow_decoder.parameters()).dtype)
        bsz = cond.size(0)
        x = torch.zeros(
            bsz,
            self.flow_decoder.action_dim_flat,
            device=cond.device,
            dtype=cond.dtype,
        )
        embodiment = "bimanual_panda" if self.act_dim == 16 else "aloha"
        start, stop = EmbodimentSlots.slice_for(embodiment, int(self.flow_decoder.action_dim))
        width = min(self.act_dim, max(0, stop - start))
        slot_mask = torch.zeros(
            1, self.flow_decoder.chunk_size, self.flow_decoder.action_dim, device=cond.device, dtype=cond.dtype
        )  # [1, C, Da]
        slot_mask[:, :, start : start + width] = 1.0
        slot_mask_flat = slot_mask.reshape(1, self.flow_decoder.action_dim_flat)  # [1, flat_dim]
        dt = 1.0 / self.num_steps
        for step_idx in range(self.num_steps):
            t = torch.full((bsz,), step_idx * dt, device=cond.device, dtype=cond.dtype)  # [B]
            vel = self.flow_decoder.predict_velocity(x, t, cond)  # [B, flat_dim]
            x = (x + dt * vel) * slot_mask_flat  # [B, flat_dim]
        chunk = x.float().view(bsz, self.flow_decoder.chunk_size, self.flow_decoder.action_dim)  # [B, C, Da]
        mean = chunk[:, 0, start : start + width]
        if mean.size(-1) < self.act_dim:
            mean = F.pad(mean, (0, self.act_dim - mean.size(-1)))
        return mean.view(*leading, self.act_dim)

    def velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        obs: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate the action-space flow velocity field ``v_theta(x_t, t, obs)``.

        Args:
            x_t: noisy action state of shape ``[B, act_dim]``.
            t: flow time in ``[0, 1]`` of shape ``[B]``.
            obs: conditioning trunk features of shape ``[B, feature_dim]``.

        Returns:
            Predicted velocity vector of shape ``[B, act_dim]`` in float32.
        """
        dec_dtype = next(self.flow_decoder.parameters()).dtype
        cond = obs[:, : self.obs_dim].to(dec_dtype)  # [B, obs_dim]
        bsz = x_t.size(0)
        embodiment = "bimanual_panda" if self.act_dim == 16 else "aloha"
        start, stop = EmbodimentSlots.slice_for(embodiment, int(self.flow_decoder.action_dim))
        width = min(self.act_dim, max(0, stop - start))
        x_chunk = torch.zeros(
            bsz,
            self.flow_decoder.chunk_size,
            self.flow_decoder.action_dim,
            device=x_t.device,
            dtype=dec_dtype,
        )  # [B, C, Da]
        x_active = x_t[:, :width].to(dec_dtype).unsqueeze(1)  # [B, 1, width]
        x_chunk[:, :, start : start + width] = x_active  # broadcast noisy state across chunk
        x_flat = x_chunk.reshape(bsz, self.flow_decoder.action_dim_flat)  # [B, flat_dim]
        vel_flat = self.flow_decoder.predict_velocity(x_flat, t.to(dec_dtype), cond)  # [B, flat_dim]
        vel_chunk = vel_flat.float().view(bsz, self.flow_decoder.chunk_size, self.flow_decoder.action_dim)  # [B, C, Da]
        vel = vel_chunk[:, 0, start : start + width]  # [B, width]
        if vel.size(-1) < self.act_dim:
            vel = F.pad(vel, (0, self.act_dim - vel.size(-1)))  # [B, act_dim]
        return vel

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        """``obs [..., feature_dim]`` -> ``Normal`` distribution over ``[..., act_dim]``."""
        mean = self(obs)
        return torch.distributions.Normal(mean, self.log_std.exp())
