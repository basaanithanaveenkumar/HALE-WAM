"""Flow-matching action head of HaloVLM: training loss and Euler ODE sampling."""

import torch

from Halo_VLA.nn.blocks.heads.sde_flow_sampler import SDEFlowSampler


class FlowActionHeadMixin:
    """Flow-matching action head of HaloVLM: training loss and Euler ODE sampling.

    Mixed into :class:`HaloVLM`; relies on the attributes its ``__init__`` sets.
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
        """Flow-matching loss for the actions at the ``<halo_action>`` positions.

        The head learns the velocity that carries Gaussian noise ``x_0`` to the true chunk
        ``x_1`` along the straight line ``x_t = (1 - t) x_0 + t x_1``.

        Args:
            action_hiddens: ``[B, n_act, emb_dim]`` from the decoder, or ``None``.
            target_actions: ``[B, T, action_dim]`` ground truth.
            action_mask_seq: ``[B, T]``, 1 for real timesteps.

            return_estimate: also return the one-step clean estimate of the first action token's
                chunk, ``x_t + (1 - t) v`` (data at ``t = 1``), ``[B, chunk, action_dim]``, and its
                flow time ``t`` ``[B]``, for losses that need the predicted actions.

        Returns:
            Scalar masked mean-squared error (0 when there are no action tokens), and with
            ``return_estimate`` also ``(estimate, t)`` (``None`` without action tokens).
        """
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

        # 1. Cut or zero-pad the targets to exactly n_chunks chunks.
        # Build x_1: target actions reshaped to [B*n_chunks, flat_dim]
        T_avail = target_actions.size(1)
        T_need = n_chunks * chunk
        if T_avail >= T_need:
            targets = target_actions[:, :T_need, :]   # [B, T_need, act_dim]
        else:
            pad = torch.zeros(B, T_need - T_avail, act_dim, device=device)
            targets = torch.cat([target_actions, pad], dim=1)
        if getattr(self.config, "delta_actions_enabled", False) and current_state is not None:
            ref = current_state[:, -1:, :act_dim].to(device=device, dtype=targets.dtype)
            targets = targets - ref
        # Flatten to one row per action chunk.
        x_1 = targets.view(B, n_chunks, flat_dim).view(B * n_chunks, flat_dim)

        # 2. Build the matching mask so padded timesteps do not count.
        T_mask = action_mask_seq.size(1)
        if T_mask >= T_need:
            mask_seq = action_mask_seq[:, :T_need].to(device=device, dtype=x_1.dtype)
        else:
            mask_pad = torch.zeros(B, T_need - T_mask, device=device, dtype=x_1.dtype)
            mask_seq = torch.cat([action_mask_seq.to(device=device, dtype=x_1.dtype), mask_pad], dim=1)
        loss_mask = (
            mask_seq.view(B, n_chunks, chunk)
                    .reshape(B * n_chunks, chunk)
                    .unsqueeze(-1)
                    .expand(-1, -1, act_dim)
        )
        if action_dim_mask is not None:
            dm = action_dim_mask.to(device=device, dtype=x_1.dtype)
            if dm.ndim == 2:
                # [B, act_dim] -> [B * n_chunks, 1, act_dim]
                dm = dm[:, :act_dim].unsqueeze(1).expand(B, n_chunks, act_dim).reshape(B * n_chunks, 1, act_dim)
            else:
                dm = dm[:, :act_dim].view(1, 1, act_dim)
            loss_mask = loss_mask * dm
        loss_mask = loss_mask.reshape(B * n_chunks, flat_dim)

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
            est_c = estimate_flat.view(k_strata * n_rows, chunk, act_dim)  # [K*N, chunk, act_dim]
            m_c = loss_mask_rep.view(k_strata * n_rows, chunk, act_dim)  # [K*N, chunk, act_dim]
            accel = est_c[:, 2:] - 2.0 * est_c[:, 1:-1] + est_c[:, :-2]  # [K*N, chunk-2, act_dim]
            m_acc = m_c[:, 2:] * m_c[:, 1:-1] * m_c[:, :-2]  # [K*N, chunk-2, act_dim]
            smooth_loss = (accel.pow(2) * m_acc).sum() / m_acc.sum().clamp(min=1.0)
            loss = loss + smooth_w * smooth_loss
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
        mask_flat = None
        if action_dim_mask is not None:
            dm = action_dim_mask.to(device=device, dtype=cond.dtype)
            if dm.ndim == 2:
                dm = dm[:, : self.action_dim].unsqueeze(1).expand(B, n_chunks, self.action_dim).reshape(B * n_chunks, 1, self.action_dim)
            else:
                dm = dm[: self.action_dim].view(1, 1, self.action_dim)
            mask_flat = dm.expand(B * n_chunks, self.action_chunk_size, self.action_dim).reshape(B * n_chunks, flat_dim)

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
        return SDEFlowSampler(
            num_steps=num_steps or self.flow_num_ode_steps,
            sigma=float(getattr(self.config, "flow_sde_sigma", 0.15) if sigma is None else sigma),
            schedule=str(getattr(self.config, "flow_sde_schedule", "cosine") if schedule is None else schedule),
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
        B, n_act, D = action_hiddens.shape
        n_traj = int(num_trajectories or getattr(self.config, "flow_num_trajectories", 4))
        flat_dim = self.action_chunk_size * self.action_dim
        sampler = self._sde_sampler(num_steps=num_steps, sigma=sigma, schedule=schedule)
        raw = sampler.sample(
            self.flow_matching_action_decoder,
            action_hiddens.view(B * n_act, D),
            flat_dim,
            n_trajectories=n_traj,
        )
        steps_plus_one = raw["chain"].size(2)
        return {
            "trajectories": raw["samples"].view(B, n_act, n_traj, self.action_chunk_size, self.action_dim).permute(0, 2, 1, 3, 4),
            "log_probs": raw["log_probs"].view(B, n_act, n_traj).permute(0, 2, 1),
            "probs": raw["probs"].view(B, n_act, n_traj).permute(0, 2, 1),
            "entropy": raw["entropy"].view(B, n_act, n_traj).permute(0, 2, 1),
            "chain": raw["chain"].view(B, n_act, n_traj, steps_plus_one, flat_dim).permute(0, 2, 1, 3, 4),
        }

    def evaluate_action_sde_log_prob(
        self,
        action_hiddens: torch.Tensor,
        chain: torch.Tensor,
        sigma: float | None = None,
        schedule: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable Gaussian SDE trajectory log-probs for PPO/GRPO policy updates."""
        B, n_traj, n_act, steps_plus_one, flat_dim = chain.shape
        D = action_hiddens.size(-1)
        sampler = self._sde_sampler(num_steps=steps_plus_one - 1, sigma=sigma, schedule=schedule)
        lp, ent = sampler.evaluate_log_prob(
            self.flow_matching_action_decoder,
            action_hiddens.view(B * n_act, D),
            chain.permute(0, 2, 1, 3, 4).reshape(B * n_act, n_traj, steps_plus_one, flat_dim),
        )
        return lp.view(B, n_act, n_traj).permute(0, 2, 1), ent.view(B, n_act, n_traj).permute(0, 2, 1)
