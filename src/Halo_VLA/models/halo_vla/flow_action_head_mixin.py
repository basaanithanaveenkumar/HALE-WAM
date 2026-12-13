"""Flow-matching action head of HaloVLM: training loss and Euler ODE sampling."""

import torch


class FlowActionHeadMixin:
    """Flow-matching action head of HaloVLM: training loss and Euler ODE sampling.

    Mixed into :class:`HaloVLM`; relies on the attributes its ``__init__`` sets.
    """

    # Training: conditional flow matching on action chunks.
    def compute_flow_loss(self, action_hiddens, target_actions, action_mask_seq, return_estimate=False):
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

        # 1. Cut or zero-pad the targets to exactly n_act chunks.
        # Build x_1: target actions reshaped to [B*n_act, flat_dim]
        T_avail = target_actions.size(1)
        T_need = n_act * chunk
        if T_avail >= T_need:
            targets = target_actions[:, :T_need, :]   # [B, T_need, act_dim]
        else:
            pad = torch.zeros(B, T_need - T_avail, act_dim, device=device)
            targets = torch.cat([target_actions, pad], dim=1)
        # Flatten to one row per action token.
        x_1 = targets.view(B, n_act, flat_dim).view(B * n_act, flat_dim)

        # 2. Build the matching mask so padded timesteps do not count.
        T_mask = action_mask_seq.size(1)
        if T_mask >= T_need:
            mask_seq = action_mask_seq[:, :T_need].to(device=device, dtype=x_1.dtype)
        else:
            mask_pad = torch.zeros(B, T_need - T_mask, device=device, dtype=x_1.dtype)
            mask_seq = torch.cat([action_mask_seq.to(device=device, dtype=x_1.dtype), mask_pad], dim=1)
        loss_mask = (
            mask_seq.view(B, n_act, chunk)
                    .reshape(B * n_act, chunk)
                    .unsqueeze(-1)
                    .expand(-1, -1, act_dim)
                    .reshape(B * n_act, flat_dim)
        )

        # 3. Each action token is an independent training sample with its own condition.
        cond = action_hiddens.view(B * n_act, D)

        # 4. Draw a random time per sample: t = 0 is pure noise, t = 1 is the true action.
        t = torch.rand(B * n_act, device=device)

        # 5. Draw the starting noise.
        x_0 = torch.randn_like(x_1)

        # 6. Point on the straight path between noise and data.
        t_expand = t.unsqueeze(-1)                     # [B*n_act, 1]
        x_t = (1.0 - t_expand) * x_0 + t_expand * x_1  # [B*n_act, flat_dim]

        # 7. Predict the velocity at that point.
        v_pred = self.flow_matching_action_decoder(x_t, t, cond)       # [B*n_act, flat_dim]

        # 8. The true velocity of a straight path is constant: end minus start.
        v_target = x_1 - x_0

        # 9. Mean-squared error over real timesteps only.
        denom = loss_mask.sum().clamp(min=1.0)
        loss = ((v_pred - v_target).pow(2) * loss_mask).sum() / denom
        if not return_estimate:
            return loss
        # 10. The clean chunk this prediction implies (exact for the "data" parametrisation).
        estimate = (x_t + (1.0 - t_expand) * v_pred).view(B, n_act, chunk, act_dim)[:, 0]
        return loss, (estimate, t.view(B, n_act)[:, 0])

    # Inference: integrate the learned velocity from noise (t = 0) to an action (t = 1).
    @torch.no_grad()
    def sample_actions(self, action_hiddens, num_steps=None):
        """Sample action chunks with Euler integration.

        Args:
            action_hiddens: ``[B, n_act, emb_dim]`` from the decoder, or ``None``.
            num_steps: integration steps; ``config.flow_num_ode_steps`` when ``None``.

        Returns:
            ``[B, n_act, chunk_size, action_dim]``, or ``None`` without action tokens.
        """
        # Nothing to decode when the prompt had no action token.
        if action_hiddens is None:
            return None

        if num_steps is None:
            num_steps = self.flow_num_ode_steps

        B, n_act, D = action_hiddens.shape
        device = action_hiddens.device
        # 1. One condition vector per action token, as in training.
        flat_dim = self.action_chunk_size * self.action_dim

        cond = action_hiddens.view(B * n_act, D)

        # 2. Start from noise.
        x = torch.randn(B * n_act, flat_dim, device=device)

        # 3. Take equal Euler steps along the predicted velocity.
        dt = 1.0 / num_steps
        for step_i in range(num_steps):
            t_val = step_i * dt
            t = torch.full((B * n_act,), t_val, device=device)

            v = self.flow_matching_action_decoder(x, t, cond)

            x = x + v * dt

        # 4. Back to [timestep, degree of freedom].
        action_preds = x.view(B, n_act, self.action_chunk_size, self.action_dim)
        return action_preds
