"""Trains a flow-matching and a MeanFlow model on the toy data and walks them from noise to data."""

from __future__ import annotations

import torch
from loguru import logger

from Halo_VLA.models.visual_prediction.mean_flow import MeanFlow
from Halo_VLA.visualization.meanflow.ring_of_blobs import RingOfBlobs
from Halo_VLA.visualization.meanflow.toy_velocity_net import ToyVelocityNet


class ToyFlows:
    """The two models, trained the same way except for the share of real intervals.

    Args:
        data: the toy distribution.
        iterations: training steps for each model.
        seed: random seed.
    """

    def __init__(self, data: RingOfBlobs, iterations: int = 12000, seed: int = 0) -> None:
        torch.manual_seed(seed)
        self.data = data
        # ratio = 0 means every sample has r = t: that is ordinary flow matching.
        self.flow_matching = self._train(MeanFlow(ratio=0.0, time_std=1.0, adaptive_power=0.0), iterations, "flow matching")
        self.mean_flow = self._train(MeanFlow(ratio=0.5, time_std=1.0, adaptive_power=1.0), iterations, "MeanFlow")

    def _train(self, objective: MeanFlow, iterations: int, name: str) -> ToyVelocityNet:
        net = ToyVelocityNet()
        optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations)
        for step in range(1, iterations + 1):
            loss = objective.loss(net, self.data.sample(512))["loss"]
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
        points, path = noise, [noise]
        for k in range(steps):
            now = torch.full((len(noise),), k / steps)
            points = points + self.flow_matching(points, now, now) / steps
            path.append(points)
        return torch.stack(path)

    @torch.no_grad()
    def walk_mean_flow(self, noise: torch.Tensor, steps: int) -> torch.Tensor:
        """MeanFlow steps, each using the average velocity of its interval: ``[steps + 1, N, 2]``."""
        return torch.stack([points for _, points in MeanFlow.trajectory(self.mean_flow, noise, steps)])
