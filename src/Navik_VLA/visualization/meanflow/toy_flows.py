"""Trains a flow-matching and a MeanFlow model on the toy data and walks them from noise to data."""

from __future__ import annotations

import torch
from loguru import logger

from Navik_VLA.core.device import resolve_device
from Navik_VLA.nn.models.visual_prediction.mean_flow import MeanFlow
from Navik_VLA.visualization.meanflow.ring_of_blobs import RingOfBlobs
from Navik_VLA.visualization.meanflow.toy_velocity_net import ToyVelocityNet


class ToyFlows:
    """The two models, trained the same way except for the share of real intervals.

    Args:
        data: the toy distribution.
        iterations: training steps for each model.
        seed: random seed.
        device: compute device (``None`` / ``"auto"`` selects CUDA/ROCm/MPS/CPU).
    """

    def __init__(
        self,
        data: RingOfBlobs,
        iterations: int = 12000,
        seed: int = 0,
        device: str | torch.device | None = None,
    ) -> None:
        torch.manual_seed(seed)
        self.data = data
        self.device = resolve_device(device)
        # ratio = 0 means every sample has r = t: that is ordinary flow matching.
        self.flow_matching = self._train(MeanFlow(ratio=0.0, time_std=1.0, adaptive_power=0.0), iterations, "flow matching")
        self.mean_flow = self._train(MeanFlow(ratio=0.5, time_std=1.0, adaptive_power=1.0), iterations, "MeanFlow")

    def _train(self, objective: MeanFlow, iterations: int, name: str) -> ToyVelocityNet:
        net = ToyVelocityNet().to(self.device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations)
        for step in range(1, iterations + 1):
            loss = objective.loss(net, self.data.sample(512).to(self.device))["loss"]
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            if step % 2000 == 0:
                logger.info("toy {}: step {} loss {:.4f}", name, step, float(loss.detach()))
        return net.eval()

    @torch.no_grad()
    def walk_flow_matching(self, noise: torch.Tensor, steps: int) -> torch.Tensor:
        """Euler steps along the instantaneous velocity: ``[steps + 1, N, 2]``."""
        out_device = noise.device
        points = noise.to(self.device)
        path = [points]
        for k in range(steps):
            now = torch.full((len(points),), k / steps, device=self.device, dtype=points.dtype)
            points = points + self.flow_matching(points, now, now) / steps
            path.append(points)
        return torch.stack(path).to(out_device)

    @torch.no_grad()
    def walk_mean_flow(self, noise: torch.Tensor, steps: int) -> torch.Tensor:
        """MeanFlow steps, each using the average velocity of its interval: ``[steps + 1, N, 2]``."""
        out_device = noise.device
        traj = MeanFlow.trajectory(self.mean_flow, noise.to(self.device), steps)
        return torch.stack([points for _, points in traj]).to(out_device)
