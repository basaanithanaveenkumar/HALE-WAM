"""Fast policy: current frame + proprioception + System 2 latent -> action chunk."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from Navik_VLA.dual_system.config import DualSystemConfig

from .action_transformer import ActionTransformer
from .fast_observation_encoder import FastObservationEncoder
from .perceiver_resampler import PerceiverResampler


class System1Policy(nn.Module):
    """Fast policy: current frame + proprioception + System 2 latent -> action chunk.

    Heads (``DualSystemConfig.policy``):

    * ``regression``: predict the chunk directly, masked L1 (DP-VLA, HiRT / RT-1).
    * ``diffusion``: DDPM with a cosine schedule (Ho et al., 2020; Nichol & Dhariwal, 2021) and
      DDIM sampling (LCB's 3D Diffuser Actor, RoboDual's DiT, DexVLA, OpenHelix). The network
      predicts the velocity ``v = sqrt(a) eps - sqrt(1 - a) x0`` (Salimans & Ho, 2022) rather
      than the noise: recovering ``x0 = sqrt(a) x_t - sqrt(1 - a) v`` needs no division by
      ``sqrt(a)``, so the first, near-pure-noise sampling step cannot amplify the prediction
      error (with noise prediction it is ~300x at ``a = 1e-5``), whatever the action scale.
    * ``flow_matching``: rectified flow, ``x_t = (1 - t) x_0 + t x_1``, velocity ``x_1 - x_0``
      (Lipman et al., 2023; Liu et al., 2023), Euler sampling (pi0).

    Args:
        config: dual-system settings.
        latent_dim: width of the projected latent tokens (= ``config.system1_dim``).
        img_size: camera resolution.
        state_dim: proprioception size.
        chunk: actions per chunk.
        action_dim: action size.
    """

    def __init__(self, config: DualSystemConfig, img_size: int, state_dim: int, chunk: int, action_dim: int) -> None:
        super().__init__()
        d = config.system1_dim
        self.config = config
        self.policy = config.policy
        self.chunk, self.action_dim = chunk, action_dim
        # 1. Observation branch: image encoder, optional token compression, proprioception MLP.
        self.obs_encoder = FastObservationEncoder(d, img_size)
        self.resampler = (PerceiverResampler(d, config.obs_resampler_tokens, config.system1_heads)
                          if config.obs_resampler_tokens else None)
        self.proprio = nn.Sequential(nn.Linear(state_dim, d), nn.GELU(), nn.Linear(d, d))
        # 2. A type embedding tells the three token kinds apart; then the action head.
        self.type_embed = nn.Parameter(torch.zeros(3, d))  # latent / observation / proprioception
        self.head = ActionTransformer(d, config.system1_layers, config.system1_heads, chunk, action_dim)
        # 3. Diffusion only: precompute the noise schedule.
        if self.policy == "diffusion":
            steps = config.diffusion_train_steps
            s = 0.008  # cosine schedule (Nichol & Dhariwal, 2021)
            x = torch.linspace(0, steps, steps + 1) / steps
            alpha_bar = torch.cos((x + s) / (1 + s) * math.pi / 2) ** 2
            alpha_bar = (alpha_bar / alpha_bar[0]).clamp(1e-5, 1.0)
            self.register_buffer("alpha_bar", alpha_bar[1:], persistent=False)

    # conditioning
    def condition(self, latent: torch.Tensor, latent_mask: torch.Tensor, image: torch.Tensor,
                  state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``[latent | observation | proprioception]`` tokens and their mask."""
        # Encode the current image and state, tag each token kind and concatenate.
        obs = self.obs_encoder(image)
        if self.resampler is not None:
            obs = self.resampler(obs)
        prop = self.proprio(state).unsqueeze(1)
        tokens = torch.cat([latent + self.type_embed[0], obs + self.type_embed[1], prop + self.type_embed[2]], 1)
        ones = torch.ones(obs.size(0), obs.size(1) + 1, device=obs.device, dtype=latent_mask.dtype)
        return tokens, torch.cat([latent_mask, ones], 1)

    # training
    def loss(self, cond, cond_mask, actions: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        """Policy loss on a ``(B, chunk, action_dim)`` target with ``(B, chunk)`` validity mask."""
        b = actions.size(0)
        weight = action_mask.unsqueeze(-1).to(actions.dtype)
        # Regression: predict the chunk directly with an L1 loss.
        if self.policy == "regression":
            pred = self.head(cond, cond_mask)
            return ((pred - actions).abs() * weight).sum() / (weight.sum() * self.action_dim).clamp_min(1.0)
        # Generative policies learn to undo noise added to the true chunk.
        noise = torch.randn_like(actions)
        if self.policy == "diffusion":
            # Diffusion: pick a noise level, mix, and predict the velocity target.
            k = torch.randint(0, self.alpha_bar.numel(), (b,), device=actions.device)
            ab = self.alpha_bar[k].view(b, 1, 1)
            noisy = ab.sqrt() * actions + (1 - ab).sqrt() * noise
            target = ab.sqrt() * noise - (1 - ab).sqrt() * actions  # v-prediction
            pred = self.head(cond, cond_mask, noisy, k)
        else:  # flow matching
            # Flow matching: a point between noise and data; the target is data minus noise.
            t = torch.rand(b, device=actions.device)
            noisy = (1 - t.view(b, 1, 1)) * noise + t.view(b, 1, 1) * actions
            target = actions - noise
            pred = self.head(cond, cond_mask, noisy, t * 1000)
        # Mean-squared error over valid timesteps.
        return (((pred - target) ** 2) * weight).sum() / (weight.sum() * self.action_dim).clamp_min(1.0)

    # inference
    @torch.no_grad()
    def sample(self, cond: torch.Tensor, cond_mask: torch.Tensor, steps: int | None = None) -> torch.Tensor:
        """An action chunk ``(B, chunk, action_dim)``."""
        if self.policy == "regression":
            return self.head(cond, cond_mask)
        steps = steps or self.config.sample_steps
        b = cond.size(0)
        # Start from noise.
        x = torch.randn(b, self.chunk, self.action_dim, device=cond.device)
        if self.policy == "flow_matching":
            # Flow matching: equal Euler steps.
            for i in range(steps):
                t = torch.full((b,), i / steps, device=cond.device)
                x = x + self.head(cond, cond_mask, x, t * 1000) / steps
            return x
        # DDIM (eta = 0) over an evenly spaced subset of the training noise levels
        levels = torch.linspace(self.alpha_bar.numel() - 1, 0, steps, device=cond.device).round().long()
        # Each step: recover the clean chunk and the noise, then re-noise to the next level.
        for i, k in enumerate(levels):
            ab = self.alpha_bar[k]
            v = self.head(cond, cond_mask, x, k.expand(b))
            x0 = ab.sqrt() * x - (1 - ab).sqrt() * v
            eps = (1 - ab).sqrt() * x + ab.sqrt() * v
            ab_prev = self.alpha_bar[levels[i + 1]] if i + 1 < len(levels) else torch.ones((), device=x.device)
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        return x
