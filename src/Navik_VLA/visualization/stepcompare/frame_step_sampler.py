"""The two ways of walking the frame predictor's ODE from noise to a picture."""

from __future__ import annotations

import torch

from Navik_VLA.nn.models.visual_prediction.mean_flow import MeanFlow, VelocityFn


class FrameStepSampler:
    """Both samplers ask the same network ``u(z, r, t)``; they differ in what they ask.

    * flow matching asks for the velocity at one instant (``r = t``) and takes Euler steps;
    * MeanFlow asks for the average velocity over the whole step (``r < t``).

    Time runs from noise at 0 to the picture at 1.
    """

    @staticmethod
    @torch.no_grad()
    def flow_matching(velocity_fn: VelocityFn, noise: torch.Tensor, steps: int) -> torch.Tensor:
        """Euler integration of the instantaneous velocity: ``noise [B, ...]`` -> sample ``[B, ...]``."""
        times = torch.linspace(0.0, 1.0, steps + 1, device=noise.device)  # [steps + 1]
        x = noise  # [B, ...]
        for k in range(steps):
            now = times[k].expand(noise.shape[0])  # [B]
            x = x + (times[k + 1] - times[k]) * velocity_fn(x, now, now)  # [B, ...]
        return x

    @staticmethod
    @torch.no_grad()
    def mean_flow(velocity_fn: VelocityFn, noise: torch.Tensor, steps: int) -> torch.Tensor:
        """MeanFlow steps: ``noise [B, ...]`` -> sample ``[B, ...]``."""
        return MeanFlow.trajectory(velocity_fn, noise, steps)[-1][1]
