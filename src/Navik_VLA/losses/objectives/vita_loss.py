"""The three action losses of VITA: flow matching, autoencoder and Flow Latent Alignment."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from Navik_VLA.core.exceptions import NavikVLAConfigError, ModelInputError

if TYPE_CHECKING:
    from Navik_VLA.nn.models.vita.vita_policy import VitaPolicy


class VitaLoss:
    """``fm * L_FM + ae * L_AE + fla * L_FLA`` (the video loss of the world model is not part of it).

    * FM: at a random point between ``z0`` and ``z1`` the network names the direction.
    * AE: demonstrated actions survive the round trip through ``z1``.
    * FLA: the actions decoded from the sampler's own output, run from ``z0`` with the same
      number of steps as at run time, match the demonstration.

    Neither ``z0`` nor ``z1`` is detached: both ends of the path are learned.

    Args:
        fm_weight, ae_weight, fla_weight: loss weights (paper: 1, 0.5, 0.25).
        rollout_steps: Euler steps of the FLA rollout; use the same number at run time.

    Raises:
        NavikVLAConfigError: for a negative weight or fewer than one step.
    """

    def __init__(
        self,
        fm_weight: float = 1.0,
        ae_weight: float = 0.5,
        fla_weight: float = 0.25,
        rollout_steps: int = 1,
    ) -> None:
        if min(fm_weight, ae_weight, fla_weight) < 0 or rollout_steps < 1:
            raise NavikVLAConfigError("loss weights must be >= 0 and rollout_steps >= 1")
        self.fm_weight, self.ae_weight, self.fla_weight = fm_weight, ae_weight, fla_weight
        self.rollout_steps = rollout_steps

    @staticmethod
    def action_l1(
        predicted: torch.Tensor, actions: torch.Tensor, action_is_pad: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Mean absolute error over the values of all real (not padded) time steps.

        Raises:
            ModelInputError: when every step is padding.
        """
        error = (predicted - actions).abs()  # [B, H, A]
        if action_is_pad is None:
            return error.mean()
        valid = (~action_is_pad.bool()).unsqueeze(-1).expand_as(error)  # [B, H, A]
        if not valid.any():
            raise ModelInputError("every action step of the batch is padding")
        return error[valid].mean()

    def __call__(
        self, policy: VitaPolicy, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """The weighted total and the three parts (as floats, for logging)."""
        z0, z1 = policy(batch)  # [B, Z] each
        actions, padding = batch["actions"], batch.get("action_is_pad")
        # 1. Flow matching at a uniformly random point of the path.
        sigma = torch.rand(z0.shape[0], device=z0.device)  # [B]
        point, direction = policy.flow.interpolate(z0, z1, sigma)  # [B, Z] each
        predicted = policy.velocity(point, sigma * policy.flow.num_train_timesteps)  # [B, Z]
        per_sample = (predicted - direction).pow(2).mean(dim=1)  # [B]
        fm = (per_sample * policy.flow.training_weight(sigma)).mean()
        # 2. The autoencoder round trip.
        ae = self.action_l1(policy.action_decoder(z1), actions, padding)
        # 3. The run-time path itself, graded on actions; skipped when it carries no weight.
        fla = (
            self.action_l1(policy.generate(z0, self.rollout_steps), actions, padding)
            if self.fla_weight > 0
            else None
        )
        total = self.fm_weight * fm + self.ae_weight * ae
        if fla is not None:
            total = total + self.fla_weight * fla
        parts = {
            "fm": float(fm.detach()),
            "ae": float(ae.detach()),
            "fla": float(fla.detach()) if fla is not None else float("nan"),
        }
        return total, parts
