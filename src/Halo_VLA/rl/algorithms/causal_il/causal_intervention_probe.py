"""Interventional probing and DAgger-style causal graph selection."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from loguru import logger
from torch import nn

from Halo_VLA.rl.algorithms.causal_il.causal_il_config import CausalILConfig
from Halo_VLA.rl.algorithms.causal_il.causal_mask_regularizer import CausalMaskRegularizer
from Halo_VLA.rl.registry import ALGORITHMS


class CausalInterventionProbe:
    """Measures causal vs. spurious reliance and selects low-risk causal graph masks.

    Registered under ``"causal_il"`` in :data:`Halo_VLA.rl.registry.ALGORITHMS`.
    """

    def __init__(
        self,
        config: CausalILConfig,
        regularizer: CausalMaskRegularizer | None = None,
    ) -> None:
        self.config = config
        self.regularizer = regularizer if regularizer is not None else CausalMaskRegularizer(config)

    def build_candidate_graphs(
        self,
        obs_dim: int | None = None,
        spurious_indices: Sequence[int] | None = None,
        device: torch.device | None = None,
        seed: int = 0,
    ) -> torch.Tensor:
        """Construct ``[K, D]`` binary candidate causal graph masks."""
        dim = self.config.obs_dim if obs_dim is None else obs_dim
        if dim <= 0:
            raise ValueError(f"obs_dim must be positive, got {dim}")
        spurious = list(self.config.spurious_indices if spurious_indices is None else spurious_indices)
        k = self.config.num_candidate_graphs
        graphs: list[torch.Tensor] = [torch.ones(dim, device=device, dtype=torch.float32)]

        if k >= 2:
            causal_only = torch.ones(dim, device=device, dtype=torch.float32)  # [D]
            for idx in spurious:
                causal_only[idx] = 0.0
            if causal_only.sum() == 0:
                raise ValueError("Cannot mask out all observation dimensions as spurious")
            graphs.append(causal_only)

        if k >= 3 and spurious:
            spurious_only = torch.zeros(dim, device=device, dtype=torch.float32)  # [D]
            for idx in spurious:
                spurious_only[idx] = 1.0
            graphs.append(spurious_only)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        while len(graphs) < k:
            probs = torch.full((dim,), 1.0 - self.config.mask_prob)  # [D]
            cand = torch.bernoulli(probs, generator=gen)  # [D]
            if cand.sum() == 0:
                cand[0] = 1.0
            graphs.append(cand.to(device=device, dtype=torch.float32))

        return torch.stack(graphs, dim=0)  # [K, D]

    def _forward_policy(
        self,
        policy: nn.Module,
        obs: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Evaluate ``policy`` on raw or mask-conditioned observations."""
        if mask is None:
            return policy(obs)  # [B, A]
        conditioned = self.regularizer.apply_mask(obs, mask)  # [B, 2*D]
        return policy(conditioned)  # [B, A]

    def _feature_sensitivity(
        self,
        policy: nn.Module,
        obs: torch.Tensor,
        base_out: torch.Tensor,
        indices: Sequence[int],
        mask: torch.Tensor | None,
        perturb_std: float,
        generator: torch.Generator | None,
    ) -> float:
        """Compute mean L2 output shift when perturbing ``indices`` with Gaussian noise."""
        if not indices:
            return 0.0
        perturbed = obs.clone()  # [B, D]
        noise = torch.randn(
            (obs.shape[0], len(indices)),
            device=obs.device,
            dtype=obs.dtype,
            generator=generator,
        )  # [B, S]
        idx_t = torch.tensor(indices, device=obs.device, dtype=torch.long)  # [S]
        perturbed[:, idx_t] = perturbed[:, idx_t] + perturb_std * noise  # [B, S]
        with torch.no_grad():
            pert_out = self._forward_policy(policy, perturbed, mask)  # [B, A]
        delta = (pert_out - base_out).norm(dim=-1)  # [B]
        return float(delta.mean().item())

    def probe(
        self,
        policy: nn.Module,
        obs: torch.Tensor,
        mask: torch.Tensor | None = None,
        spurious_indices: Sequence[int] | None = None,
        perturb_std: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> dict[str, float]:
        """Quantify causal sensitivity and spurious reliance via targeted interventions."""
        if obs.dim() != 2 or obs.shape[-1] != self.config.obs_dim:
            raise ValueError(
                f"Expected obs shape [B, {self.config.obs_dim}], got {tuple(obs.shape)}"
            )
        if perturb_std <= 0.0:
            raise ValueError(f"perturb_std must be positive, got {perturb_std}")
        spurious = list(self.config.spurious_indices if spurious_indices is None else spurious_indices)
        spurious_set = set(spurious)
        causal = [i for i in range(self.config.obs_dim) if i not in spurious_set]
        if not causal:
            raise ValueError("At least one non-spurious causal feature index is required")

        with torch.no_grad():
            base_out = self._forward_policy(policy, obs, mask)  # [B, A]

        causal_sens = self._feature_sensitivity(
            policy, obs, base_out, causal, mask, perturb_std, generator
        )
        spurious_rel = self._feature_sensitivity(
            policy, obs, base_out, spurious, mask, perturb_std, generator
        )
        denom = causal_sens + spurious_rel + 1e-8
        return {
            "causal_sensitivity": causal_sens,
            "spurious_reliance": spurious_rel,
            "reliance_ratio": spurious_rel / denom,
        }

    def select_graph(
        self,
        rollout_scores: torch.Tensor | Sequence[float],
        candidate_masks: torch.Tensor | None = None,
        mode: str = "max",
    ) -> tuple[int, torch.Tensor]:
        """Select the best candidate causal graph mask from online rollout scores."""
        if mode not in ("max", "min"):
            raise ValueError(f"mode must be 'max' or 'min', got {mode!r}")
        scores = torch.as_tensor(rollout_scores, dtype=torch.float32)  # [K]
        if scores.dim() != 1 or scores.numel() == 0:
            raise ValueError(f"Expected non-empty 1D rollout_scores, got shape {tuple(scores.shape)}")
        masks = (
            self.build_candidate_graphs(device=scores.device)
            if candidate_masks is None
            else candidate_masks
        )  # [K, D]
        if masks.shape[0] != scores.shape[0]:
            raise ValueError(
                f"Candidate mask count ({masks.shape[0]}) must match rollout_scores ({scores.shape[0]})"
            )
        best_idx = int(torch.argmax(scores).item() if mode == "max" else torch.argmin(scores).item())
        logger.debug(
            "CausalInterventionProbe selected graph {} (mode={}, score={:.4f})",
            best_idx,
            mode,
            float(scores[best_idx].item()),
        )
        return best_idx, masks[best_idx]


if "causal_il" not in ALGORITHMS:
    ALGORITHMS.add("causal_il", CausalInterventionProbe)
