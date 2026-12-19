"""RL actor wrapping Halo-VLM's pretrained flow-matching action decoder (no separate MLP)."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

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
        num_steps: int = 4,
    ) -> None:
        super().__init__()
        self.flow_decoder = trunk.vlm.flow_matching_action_decoder
        self.obs_dim = int(trunk.model_config.emb_dim)
        self.act_dim = int(act_dim)
        self.num_steps = max(1, int(num_steps))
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
        dt = 1.0 / self.num_steps
        for step_idx in range(self.num_steps):
            t = torch.full((bsz,), step_idx * dt, device=cond.device, dtype=cond.dtype)
            vel = self.flow_decoder(x, t, cond)
            x = x + dt * vel
        chunk = x.float().view(bsz, self.flow_decoder.chunk_size, self.flow_decoder.action_dim)
        mean = chunk[:, 0, : self.act_dim]
        if mean.size(-1) < self.act_dim:
            mean = F.pad(mean, (0, self.act_dim - mean.size(-1)))
        return mean.view(*leading, self.act_dim)

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        """``obs [..., feature_dim]`` -> ``Normal`` distribution over ``[..., act_dim]``."""
        mean = self(obs)
        return torch.distributions.Normal(mean, self.log_std.exp())
