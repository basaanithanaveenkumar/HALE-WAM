"""Decoder sequence helpers and depth-consistency action scoring for NavikVLM."""

from __future__ import annotations

import torch
import torch.nn as nn

from Navik_VLA.core.exceptions import ModelStateError


class NavikVLMSequenceMixin:
    """Decoder introspection, hidden-state extraction, and depth-consistent action selection.

    Mixed into :class:`NavikVLM`; relies on the attributes its ``__init__`` sets.
    """

    @property
    def layer_width(self) -> int:
        """Width of the decoder's hidden states (``emb_dim`` or the LLM's hidden size)."""
        return self.language.hidden_size if self.language is not None else self.config.emb_dim

    def sequence_token_ids(self, input_ids: torch.Tensor, num_prefix: int, num_extra: int = 0) -> torch.Tensor:
        """Token ids aligned with ``[image prefix, text/states, extra]``."""
        B = input_ids.size(0)
        parts = [input_ids.new_full((B, num_prefix), self.config.image_token_id), input_ids]
        if num_extra:
            pad = getattr(self.language.tokenizer, "pad_token_id", None) if self.language is not None else None
            parts.append(input_ids.new_full((B, num_extra), pad or 0))
        return torch.cat(parts, dim=1)  # [B, T]

    def _run_own_decoder(self, embeddings, pad_mask, input_ids, num_prefix: int, num_extra: int = 0) -> torch.Tensor:
        """Hidden states ``[B, T, D]`` of the built-in decoder: single transformer or MoT."""
        bool_mask = pad_mask.bool() if pad_mask is not None else None  # [B, T]
        if self.mot_decoder is None:
            return self.causal_decoder(embeddings, pad_mask=bool_mask, positional=self.positional_encoding)
        owner = self.assign_experts(self.sequence_token_ids(input_ids, num_prefix, num_extra))  # [B, T]
        return self.mot_decoder(embeddings, owner, pad_mask=bool_mask, positional=self.positional_encoding)

    def decoder_layers(self) -> nn.ModuleList:
        """The decoder's transformer blocks (built-in or pretrained LLM), in order."""
        if self.language is None:
            return (self.mot_decoder or self.causal_decoder).layers
        candidates = [
            m
            for n, m in self.language.llm.named_modules()
            if isinstance(m, nn.ModuleList) and n.endswith("layers") and len(m) > 0
        ]
        if not candidates:
            raise ModelStateError("could not locate the LLM backbone's decoder layers")
        return max(candidates, key=len)

    def encode_sequence(
        self,
        images,
        input_ids,
        attention_mask,
        states,
        *,
        extra_embeds=None,
        capture_layer=None,
    ):
        """Run the vision-language decoder and return its hidden states (no task heads)."""
        B, device = input_ids.size(0), input_ids.device
        combined, num_prefix, num_images, _ = self._embed_inputs(images, input_ids, states)
        prefix = self._image_prefix_mask(input_ids, num_prefix, num_images, attention_mask.dtype)  # [B, P_img]
        mask = torch.cat([prefix, attention_mask], dim=1)  # [B, P_img + L]

        num_extra = 0
        if extra_embeds is not None:
            extra = self.language.project_in(extra_embeds) if self.language is not None else extra_embeds
            combined = torch.cat([combined, extra.to(combined.dtype)], dim=1)  # [B, T, W]
            mask = torch.cat([mask, torch.ones(B, extra.size(1), device=device, dtype=mask.dtype)], dim=1)
            num_extra = extra.size(1)

        input_embeds = combined
        if self.language is None:
            combined = self.positional_encoding.encode_embeddings(
                combined, self._empty_prefix_length(input_ids, num_prefix, num_images)
            )

        captured: dict[str, torch.Tensor] = {}
        handle = None
        if capture_layer is not None:
            def grab(_module, _inputs, output):
                captured["h"] = output[0] if isinstance(output, tuple) else output
            handle = self.decoder_layers()[capture_layer].register_forward_hook(grab)
        try:
            if self.language is not None:
                logits, hidden = self.language(
                    combined, mask, self.sequence_token_ids(input_ids, num_prefix, num_extra)
                )
            else:
                hidden = self._run_own_decoder(combined, mask, input_ids, num_prefix, num_extra)
                logits = self.lm_head(hidden)
        finally:
            if handle is not None:
                handle.remove()
        return {
            "hidden": hidden,
            "mask": mask,
            "logits": logits,
            "num_prefix": num_prefix,
            "text_len": input_ids.size(1),
            "num_extra": num_extra,
            "input_embeds": input_embeds,
            "layer_hidden": captured.get("h"),
        }

    @torch.no_grad()
    def predict_actions_with_depth_consistency(
        self,
        past_rgb: torch.Tensor,
        action_hiddens: torch.Tensor | None,
        depth_now: torch.Tensor | None = None,
        states_now: torch.Tensor | None = None,
        consistency_scorer: nn.Module | None = None,
        visual_context_emb: torch.Tensor | None = None,
        world_video_query_hiddens: torch.Tensor | None = None,
        num_trajectories: int | None = None,
        num_depth_hypotheses: int | None = None,
        num_future_frames: int = 4,
        image_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Sample candidate action trajectories and score them with predicted future depth."""
        if action_hiddens is None:
            return {}
        n_traj = int(
            num_trajectories
            if num_trajectories is not None
            else getattr(self.config, "flow_num_trajectories", 1)
        )
        if getattr(self.config, "flow_sde_enabled", False) or n_traj > 1:
            sde_out = self.sample_actions_sde(action_hiddens, num_trajectories=n_traj)
            trajectories = sde_out["trajectories"]
            log_probs = sde_out["log_probs"]
        else:
            trajectories = self.sample_actions(action_hiddens).unsqueeze(1)
            log_probs = None

        depth_out = self.predict_n_depth_futures(
            past_rgb,
            visual_context_emb=visual_context_emb,
            num_frames=num_future_frames,
            n_hypotheses=num_depth_hypotheses,
            world_video_query_hiddens=world_video_query_hiddens,
            image_mask=image_mask,
            action_hiddens=action_hiddens,
        )
        depth_hyp = depth_out.get("depth")
        ego_motion = depth_out.get("ego_motion")

        best_index = torch.zeros(trajectories.size(0), dtype=torch.long, device=trajectories.device)
        residuals = None
        consistency_probs = None
        if (
            consistency_scorer is not None
            and depth_hyp is not None
            and depth_now is not None
            and states_now is not None
        ):
            scored = consistency_scorer.score_trajectories(
                depth_now=depth_now,
                depth_hypotheses=depth_hyp,
                action_trajectories=trajectories[:, :, 0, :, : states_now.size(-1)],
                states_now=states_now,
                ego_motion=ego_motion,
            )
            residuals = scored["residuals"]
            consistency_probs = scored["consistency_probs"]
            best_index = scored["best_index"]

        batch_idx = torch.arange(trajectories.size(0), device=trajectories.device)
        return {
            "best_actions": trajectories[batch_idx, best_index],
            "trajectories": trajectories,
            "log_probs": log_probs,
            "depth_hypotheses": depth_hyp,
            "ego_motion": ego_motion,
            "residuals": residuals,
            "consistency_probs": consistency_probs,
            "best_index": best_index,
        }
