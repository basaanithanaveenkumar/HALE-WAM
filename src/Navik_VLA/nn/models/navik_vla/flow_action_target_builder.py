"""Target and mask preparation helper for NavikVLM's flow-matching action head."""

from __future__ import annotations

import torch


class FlowActionTargetBuilder:
    """Prepares padded/masked action targets and smoothness regularization."""

    @staticmethod
    def build_targets_and_mask(
        config,
        target_actions: torch.Tensor,
        action_mask_seq: torch.Tensor,
        action_dim_mask: torch.Tensor | None,
        current_state: torch.Tensor | None,
        *,
        batch_size: int,
        n_chunks: int,
        chunk_size: int,
        act_dim: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cut or zero-pad targets and build the combined timestep + embodiment mask."""
        flat_dim = chunk_size * act_dim
        t_need = n_chunks * chunk_size
        t_avail = target_actions.size(1)
        if t_avail >= t_need:
            targets = target_actions[:, :t_need, :]  # [B, T_need, act_dim]
        else:
            pad = torch.zeros(batch_size, t_need - t_avail, act_dim, device=device)  # [B, pad, act_dim]
            targets = torch.cat([target_actions, pad], dim=1)  # [B, T_need, act_dim]
        if getattr(config, "delta_actions_enabled", False) and current_state is not None:
            ref = current_state[:, -1:, :act_dim].to(device=device, dtype=targets.dtype)  # [B, 1, act_dim]
            targets = targets - ref  # [B, T_need, act_dim]
        x_1 = targets.view(batch_size, n_chunks, flat_dim).view(batch_size * n_chunks, flat_dim)

        t_mask = action_mask_seq.size(1)
        if t_mask >= t_need:
            mask_seq = action_mask_seq[:, :t_need].to(device=device, dtype=x_1.dtype)  # [B, T_need]
        else:
            mask_pad = torch.zeros(batch_size, t_need - t_mask, device=device, dtype=x_1.dtype)
            mask_seq = torch.cat([action_mask_seq.to(device=device, dtype=x_1.dtype), mask_pad], dim=1)
        loss_mask = (
            mask_seq.view(batch_size, n_chunks, chunk_size)
            .reshape(batch_size * n_chunks, chunk_size)
            .unsqueeze(-1)
            .expand(-1, -1, act_dim)
        )  # [B*n_chunks, chunk, act_dim]
        if action_dim_mask is not None:
            dm = action_dim_mask.to(device=device, dtype=x_1.dtype)
            if dm.ndim == 2:
                dm = dm[:, :act_dim].unsqueeze(1).expand(batch_size, n_chunks, act_dim).reshape(
                    batch_size * n_chunks, 1, act_dim
                )
            else:
                dm = dm[:, :act_dim].view(1, 1, act_dim)
            loss_mask = loss_mask * dm
        return x_1, loss_mask.reshape(batch_size * n_chunks, flat_dim)

    @staticmethod
    def smoothness_penalty(
        estimate_flat: torch.Tensor,
        loss_mask_rep: torch.Tensor,
        chunk_size: int,
        act_dim: int,
    ) -> torch.Tensor:
        """Compute masked second-order acceleration penalty across an action chunk."""
        rows = estimate_flat.size(0)
        est_c = estimate_flat.view(rows, chunk_size, act_dim)  # [K*N, chunk, act_dim]
        m_c = loss_mask_rep.view(rows, chunk_size, act_dim)  # [K*N, chunk, act_dim]
        accel = est_c[:, 2:] - 2.0 * est_c[:, 1:-1] + est_c[:, :-2]  # [K*N, chunk-2, act_dim]
        m_acc = m_c[:, 2:] * m_c[:, 1:-1] * m_c[:, :-2]  # [K*N, chunk-2, act_dim]
        return (accel.pow(2) * m_acc).sum() / m_acc.sum().clamp(min=1.0)
