"""Measures a trained VITA policy on held-out toy samples."""

from __future__ import annotations

import torch

from Navik_VLA.data.datasets.toy_dots import DotReachTask
from Navik_VLA.nn.models.vita import VitaPolicy


class VitaToyEvaluator:
    """Action error of the run-time path, with the numbers needed to read it.

    Args:
        task: the toy task.
        samples: held-out samples.
        seed: draws the same samples every time.
        device: where the policy lives.
    """

    def __init__(
        self, task: DotReachTask, samples: int = 2000, seed: int = 12345, device: str = "cpu"
    ) -> None:
        self.task, self.samples, self.seed, self.device = task, samples, seed, device

    @torch.no_grad()
    def evaluate(self, policy: VitaPolicy, steps: tuple[int, ...] = (1, 2, 10)) -> dict[str, float]:
        """Mean absolute action error per number of Euler steps, plus reference values.

        Returns:
            ``l1_k<K>`` per step count; ``l1_average_path`` for always answering the mean path;
            ``l1_autoencoder`` for decoding the true ``z1``; ``z0_spread`` and ``z1_spread``, the
            mean standard deviation of each latent across samples (near 0 means collapse).
        """
        torch.manual_seed(self.seed)
        batch = {
            name: value.to(self.device) for name, value in self.task.batch(self.samples).items()
        }
        actions = batch["actions"]
        was_training = policy.training
        policy.eval()
        try:
            z0, z1 = policy(batch)
            report = {
                f"l1_k{k}": float((policy.generate(z0, k) - actions).abs().mean()) for k in steps
            }
            report["l1_average_path"] = float((actions - actions.mean(dim=0)).abs().mean())
            report["l1_autoencoder"] = float((policy.action_decoder(z1) - actions).abs().mean())
            report["z0_spread"] = float(z0.std(dim=0).mean())
            report["z1_spread"] = float(z1.std(dim=0).mean())
        finally:
            policy.train(was_training)
        return report
