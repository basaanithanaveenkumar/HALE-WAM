"""Spatiotemporal token context and lifting metric aggregation helpers."""

from __future__ import annotations

import torch

from Navik_VLA.nn.models.visual_prediction.rgb_frame_predictor import _frame_pos_embedding


class SpatiotemporalFrameContext:
    """Aggregates per-frame lifting diagnostics and packs frame tokens for DiT cross-attention."""

    @staticmethod
    def mean_metrics(frame_metrics: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """Average per-frame lifting diagnostics across every frame in a multi-frame batch."""
        if not frame_metrics:
            return {}
        keys = frame_metrics[0].keys()
        return {k: torch.stack([m[k] for m in frame_metrics if k in m]).mean() for k in keys}

    @staticmethod
    def build(
        frame_tokens: torch.Tensor,
        image_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Flatten ``frame_tokens [B, N, P, D]`` to ``[B, N*P, D]`` with temporal embeddings."""
        batch, n_frames, n_patches, dim = frame_tokens.shape
        frame_ids = torch.arange(n_frames, device=frame_tokens.device)  # [N]
        t_pos = _frame_pos_embedding(frame_ids, dim).to(dtype=frame_tokens.dtype)  # [N, D]
        seq = frame_tokens + t_pos.view(1, n_frames, 1, dim)  # [B, N, P, D]
        if image_mask is not None:
            mask = image_mask[:, :n_frames].to(device=frame_tokens.device, dtype=frame_tokens.dtype)  # [B, N]
            seq = seq * mask.view(batch, n_frames, 1, 1)  # [B, N, P, D]
        return seq.reshape(batch, n_frames * n_patches, dim)  # [B, N*P, D]
