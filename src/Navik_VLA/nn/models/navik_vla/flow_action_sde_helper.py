"""Stateless SDE sampling and log-probability helpers for NavikVLM's flow action head."""

from __future__ import annotations

import torch

from Navik_VLA.nn.blocks.heads.sde_flow_sampler import SDEFlowSampler


class FlowActionSdeHelper:
    """Builds :class:`SDEFlowSampler` instances and reshapes trajectory/log-prob outputs."""

    @staticmethod
    def build_sampler(
        config,
        default_steps: int,
        *,
        num_steps: int | None = None,
        sigma: float | None = None,
        schedule: str | None = None,
    ) -> SDEFlowSampler:
        """Create an :class:`SDEFlowSampler` using explicit overrides or config defaults."""
        steps = num_steps or default_steps
        eff_sigma = float(getattr(config, "flow_sde_sigma", 0.15) if sigma is None else sigma)
        eff_sched = str(getattr(config, "flow_sde_schedule", "cosine") if schedule is None else schedule)
        return SDEFlowSampler(num_steps=steps, sigma=eff_sigma, schedule=eff_sched)

    @staticmethod
    def sample_trajectories(
        decoder,
        action_hiddens: torch.Tensor,
        sampler: SDEFlowSampler,
        *,
        n_traj: int,
        chunk_size: int,
        action_dim: int,
    ) -> dict[str, torch.Tensor]:
        """Sample ``n_traj`` stochastic trajectories per token and reshape to ``[B, N, ...]``."""
        batch, n_act, dim = action_hiddens.shape
        flat_dim = chunk_size * action_dim
        cond = action_hiddens.view(batch * n_act, dim)  # [B*n_act, D]
        raw = sampler.sample(decoder, cond, flat_dim, n_trajectories=n_traj)
        steps_plus_one = raw["chain"].size(2)
        return {
            "trajectories": raw["samples"].view(batch, n_act, n_traj, chunk_size, action_dim).permute(0, 2, 1, 3, 4),
            "log_probs": raw["log_probs"].view(batch, n_act, n_traj).permute(0, 2, 1),
            "probs": raw["probs"].view(batch, n_act, n_traj).permute(0, 2, 1),
            "entropy": raw["entropy"].view(batch, n_act, n_traj).permute(0, 2, 1),
            "chain": raw["chain"].view(batch, n_act, n_traj, steps_plus_one, flat_dim).permute(0, 2, 1, 3, 4),
        }

    @staticmethod
    def evaluate_log_prob(
        decoder,
        action_hiddens: torch.Tensor,
        chain: torch.Tensor,
        sampler: SDEFlowSampler,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate differentiable SDE log-probabilities and entropy over ``chain``."""
        batch, n_traj, n_act, steps_plus_one, flat_dim = chain.shape
        dim = action_hiddens.size(-1)
        cond = action_hiddens.view(batch * n_act, dim)  # [B*n_act, D]
        flat_chain = chain.permute(0, 2, 1, 3, 4).reshape(batch * n_act, n_traj, steps_plus_one, flat_dim)
        lp, ent = sampler.evaluate_log_prob(decoder, cond, flat_chain)
        return lp.view(batch, n_act, n_traj).permute(0, 2, 1), ent.view(batch, n_act, n_traj).permute(0, 2, 1)

    @staticmethod
    def build_flat_action_mask(
        action_dim_mask: torch.Tensor | None,
        *,
        batch: int,
        n_chunks: int,
        chunk_size: int,
        action_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Broadcast ``action_dim_mask`` to ``[B*n_chunks, chunk_size*action_dim]``."""
        if action_dim_mask is None:
            return None
        dm = action_dim_mask.to(device=device, dtype=dtype)
        if dm.ndim == 2:
            dm = dm[:, :action_dim].unsqueeze(1).expand(batch, n_chunks, action_dim)  # [B, n_chunks, A]
            dm = dm.reshape(batch * n_chunks, 1, action_dim)  # [B*n_chunks, 1, A]
        else:
            dm = dm[:action_dim].view(1, 1, action_dim)  # [1, 1, A]
        expanded = dm.expand(batch * n_chunks, chunk_size, action_dim)  # [B*n_chunks, C, A]
        return expanded.reshape(batch * n_chunks, chunk_size * action_dim)  # [B*n_chunks, C*A]
