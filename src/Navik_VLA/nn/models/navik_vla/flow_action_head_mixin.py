"""Flow-matching action head of NavikVLM: training loss and Euler ODE sampling."""

import torch

from Navik_VLA.nn.blocks.heads.sde_flow_sampler import SDEFlowSampler
from Navik_VLA.nn.models.navik_vla.flow_action_sde_helper import FlowActionSdeHelper
from Navik_VLA.nn.models.navik_vla.flow_action_target_builder import FlowActionTargetBuilder


class FlowActionHeadMixin:
    """Flow-matching action head of NavikVLM: training loss and Euler ODE sampling.

    Mixed into :class:`NavikVLM`; relies on the attributes its ``__init__`` sets.
    """

    def _use_action_query_xattn(self, n_act: int) -> bool:
        """True when multiple ``<halo_action>`` tokens cross-attend into one action chunk."""
        cfg_q = max(1, int(getattr(self.config, "num_action_query_tokens", 1)))
        return n_act > 1 and n_act == cfg_q

    # Training: conditional flow matching on action chunks.
    def compute_flow_loss(
        self,
        action_hiddens,
        target_actions,
        action_mask_seq,
        return_estimate=False,
        action_dim_mask=None,
        current_state=None,
    ):
        """Flow-matching loss on ``<halo_action>`` tokens; optionally returns ``(estimate, t)``."""
        if action_hiddens is None:
            zero = torch.tensor(0.0, device=target_actions.device)
            return (zero, None) if return_estimate else zero

        B, n_act, D = action_hiddens.shape
        device = action_hiddens.device
        chunk = self.action_chunk_size
        act_dim = self.action_dim
        flat_dim = chunk * act_dim  # total dims per action token
        use_xattn_q = self._use_action_query_xattn(n_act)
        n_chunks = 1 if use_xattn_q else n_act

        # 1. Cut/pad targets and build combined timestep + embodiment mask.
        x_1, loss_mask = FlowActionTargetBuilder.build_targets_and_mask(
            self.config, target_actions, action_mask_seq, action_dim_mask, current_state,
            batch_size=B, n_chunks=n_chunks, chunk_size=chunk, act_dim=act_dim, device=device,
        )

        # 3. Cross-attend all Q query tokens into 1 chunk (or 1 token per chunk in legacy mode).
        cond = action_hiddens if use_xattn_q else action_hiddens.view(B * n_act, D)  # [B, Q, D] or [N, D]
        n_rows = B * n_chunks
        k_strata = 4

        # 4. Stratified flow times across [0, 1) (4 strata per chunk) cut gradient variance.
        strata = torch.arange(k_strata, device=device, dtype=x_1.dtype).unsqueeze(1)  # [K, 1]
        t_k = (strata + torch.rand(k_strata, n_rows, device=device, dtype=x_1.dtype)) / float(k_strata)  # [K, N]
        t = t_k.reshape(k_strata * n_rows)  # [K*N]

        # 5. Tile targets, masks, and condition once across all K strata (zero extra VLM/DiT passes).
        x_1_rep = x_1.repeat(k_strata, 1)  # [K*N, flat_dim]
        loss_mask_rep = loss_mask.repeat(k_strata, 1)  # [K*N, flat_dim]
        cond_rep = cond.repeat(k_strata, 1, 1) if use_xattn_q else cond.repeat(k_strata, 1)  # [K*B, Q, D] or [K*N, D]
        # Mask initial noise so untrained padded embodiment slots stay strictly zero.
        x_0 = torch.randn_like(x_1_rep) * loss_mask_rep  # [K*N, flat_dim]

        # 6. Point on the straight path between noise and data.
        t_expand = t.unsqueeze(-1)  # [K*N, 1]
        x_t = (1.0 - t_expand) * x_0 + t_expand * x_1_rep  # [K*N, flat_dim]

        # 7. Mean-squared error over real timesteps only (clean x_1 MSE for "data", else velocity MSE).
        denom = loss_mask_rep.sum().clamp(min=1.0)
        if getattr(self.flow_matching_action_decoder, "prediction", "velocity") == "data":
            x_1_pred = self.flow_matching_action_decoder(x_t, t, cond_rep)  # [K*N, flat_dim]
            loss = ((x_1_pred - x_1_rep).pow(2) * loss_mask_rep).sum() / denom
            estimate_flat = x_1_pred  # [K*N, flat_dim]
        else:
            v_pred = self.flow_matching_action_decoder.predict_velocity(x_t, t, cond_rep)  # [K*N, flat_dim]
            v_target = x_1_rep - x_0  # [K*N, flat_dim]
            loss = ((v_pred - v_target).pow(2) * loss_mask_rep).sum() / denom
            estimate_flat = x_t + (1.0 - t_expand) * v_pred  # [K*N, flat_dim]
        smooth_w = float(getattr(self.config, "action_smoothness_weight", 0.0))
        if smooth_w > 0.0 and chunk >= 3:
            loss = loss + smooth_w * FlowActionTargetBuilder.smoothness_penalty(
                estimate_flat, loss_mask_rep, chunk, act_dim
            )
        if not return_estimate:
            return loss
        # 10. Return the highest-SNR stratum (k = K - 1, t in [0.75, 1.0)) for downstream losses.
        est_hi = estimate_flat[(k_strata - 1) * n_rows :]  # [N, flat_dim]
        t_hi = t[(k_strata - 1) * n_rows :]  # [N]
        estimate = est_hi.view(B, n_chunks, chunk, act_dim)[:, 0]  # [B, chunk, act_dim]
        return loss, (estimate, t_hi.view(B, n_chunks)[:, 0])

    # Inference: integrate the learned velocity from noise (t = 0) to an action (t = 1).
    @torch.no_grad()
    def sample_actions(self, action_hiddens, num_steps=None, current_state=None, action_dim_mask=None):
        """Sample action chunks with Euler ODE integration (or SDE when ``flow_sde_enabled``)."""
        if action_hiddens is None:
            return None

        if getattr(self.config, "flow_sde_enabled", False):
            sde = self.sample_actions_sde(action_hiddens, num_trajectories=1, num_steps=num_steps)
            return sde["trajectories"][:, 0]

        if num_steps is None:
            num_steps = self.flow_num_ode_steps

        B, n_act, D = action_hiddens.shape
        device = action_hiddens.device
        # 1. Cross-attend all Q query tokens into 1 chunk (or 1 token per chunk in legacy mode).
        flat_dim = self.action_chunk_size * self.action_dim
        use_xattn_q = self._use_action_query_xattn(n_act)
        n_chunks = 1 if use_xattn_q else n_act

        cond = action_hiddens if use_xattn_q else action_hiddens.view(B * n_act, D)  # [B, Q, D] or [B*n_act, D]
        mask_flat = FlowActionSdeHelper.build_flat_action_mask(
            action_dim_mask, batch=B, n_chunks=n_chunks, chunk_size=self.action_chunk_size,
            action_dim=self.action_dim, device=device, dtype=cond.dtype,
        )

        # 2. Start from noise (zeroed on inactive padded embodiment slots).
        x = torch.randn(B * n_chunks, flat_dim, device=device)  # [B*n_chunks, flat_dim]
        if mask_flat is not None:
            x = x * mask_flat  # [B*n_chunks, flat_dim]

        # 3. Take equal Euler steps along the predicted velocity.
        dt = 1.0 / num_steps
        for step_i in range(num_steps):
            t_val = step_i * dt
            t = torch.full((B * n_chunks,), t_val, device=device)  # [B*n_chunks]

            v = self.flow_matching_action_decoder.predict_velocity(x, t, cond)  # [B*n_chunks, flat_dim]

            x = x + v * dt  # [B*n_chunks, flat_dim]
            if mask_flat is not None:
                x = x * mask_flat  # [B*n_chunks, flat_dim]

        # 4. Back to [timestep, degree of freedom].
        action_preds = x.view(B, n_chunks, self.action_chunk_size, self.action_dim)
        if getattr(self.config, "delta_actions_enabled", False) and current_state is not None:
            ref = current_state[:, -1:, : self.action_dim].unsqueeze(1).to(
                device=action_preds.device, dtype=action_preds.dtype
            )
            action_preds = action_preds + ref
        return action_preds

    def _sde_sampler(
        self,
        num_steps: int | None = None,
        sigma: float | None = None,
        schedule: str | None = None,
    ) -> SDEFlowSampler:
        return FlowActionSdeHelper.build_sampler(
            self.config, self.flow_num_ode_steps, num_steps=num_steps, sigma=sigma, schedule=schedule
        )

    @torch.no_grad()
    def sample_actions_sde(
        self,
        action_hiddens: torch.Tensor | None,
        num_trajectories: int | None = None,
        num_steps: int | None = None,
        sigma: float | None = None,
        schedule: str | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """Sample ``N`` stochastic SDE action trajectories with exact Gaussian step log-probs."""
        if action_hiddens is None:
            return None
        n_traj = int(num_trajectories or getattr(self.config, "flow_num_trajectories", 4))
        sampler = self._sde_sampler(num_steps=num_steps, sigma=sigma, schedule=schedule)
        return FlowActionSdeHelper.sample_trajectories(
            self.flow_matching_action_decoder,
            action_hiddens,
            sampler,
            n_traj=n_traj,
            chunk_size=self.action_chunk_size,
            action_dim=self.action_dim,
        )

    def evaluate_action_sde_log_prob(
        self,
        action_hiddens: torch.Tensor,
        chain: torch.Tensor,
        sigma: float | None = None,
        schedule: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable Gaussian SDE trajectory log-probs for PPO/GRPO policy updates."""
        sampler = self._sde_sampler(num_steps=chain.size(3) - 1, sigma=sigma, schedule=schedule)
        return FlowActionSdeHelper.evaluate_log_prob(
            self.flow_matching_action_decoder, action_hiddens, chain, sampler
        )
