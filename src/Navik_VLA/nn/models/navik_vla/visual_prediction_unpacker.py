"""Unpacks raw world-model prediction tensors into modality-keyed dicts."""

from __future__ import annotations

import torch

from Navik_VLA.data.generation.geometry_encoding import decode_depth


class VisualPredictionUnpacker:
    """Slices RGB, metric depth, unit normals, and optical flow from predictor outputs."""

    @staticmethod
    def unpack_autoregressive(
        vp,
        samples: torch.Tensor,
        *,
        visual_context_emb: torch.Tensor,
        num_frames: int,
        world_video_query_hiddens: torch.Tensor | None,
        batch_size: int,
    ) -> dict[str, torch.Tensor]:
        """Unpack ``[B, F, C_all, H, W]`` autoregressive rollout into a modality dict."""
        result: dict[str, torch.Tensor] = {}
        if vp.targets.has_rgb:
            result["rgb"] = samples[:, :, : vp.rgb_channels]  # [B, F, 3, H, W]
        if vp.geometry_channels:
            geom = samples[:, :, vp.rgb_channels :]  # [B, F, G, H, W]
            offset = vp.rgb_channels
            if "depth" in vp.targets.names:
                sl = vp.targets.slice("depth")
                result["depth"] = decode_depth(geom[:, :, sl.start - offset : sl.stop - offset])  # [B, F, 1, H, W]
            if "normal" in vp.targets.names:
                sl = vp.targets.slice("normal")
                raw_n = geom[:, :, sl.start - offset : sl.stop - offset]  # [B, F, 3, H, W]
                result["normal"] = torch.nn.functional.normalize(raw_n, dim=2)  # [B, F, 3, H, W]
            if "optical_flow" in vp.targets.names:
                sl = vp.targets.slice("optical_flow")
                result["optical_flow"] = geom[:, :, sl.start - offset : sl.stop - offset]  # [B, F, 2, H, W]
        if vp.ego_motion_head is not None:
            cond = vp._create_all_frame_contexts(
                visual_context_emb, num_frames, world_video_query_hiddens
            )
            result["ego_motion"] = vp.ego_motion_head(cond).view(batch_size, num_frames, 6)  # [B, F, 6]
        return result

    @staticmethod
    def unpack_hypotheses(vp, raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Unpack ``[B, N, F, C_all, H, W]`` multi-hypothesis rollout into a modality dict."""
        frames = raw["frames"]  # [B, N, F, C, H, W]
        out: dict[str, torch.Tensor] = {}
        if vp.targets.has_rgb:
            out["rgb"] = frames[:, :, :, vp.targets.slice("rgb")]  # [B, N, F, 3, H, W]
        if vp.targets.has_depth:
            out["depth"] = decode_depth(frames[:, :, :, vp.targets.slice("depth")])  # [B, N, F, 1, H, W]
        if vp.targets.has_normal:
            raw_n = frames[:, :, :, vp.targets.slice("normal")]  # [B, N, F, 3, H, W]
            out["normal"] = torch.nn.functional.normalize(raw_n, dim=3)  # [B, N, F, 3, H, W]
        if vp.targets.has_optical_flow:
            out["optical_flow"] = frames[:, :, :, vp.targets.slice("optical_flow")]  # [B, N, F, 2, H, W]
        if "ego_motion" in raw:
            out["ego_motion"] = raw["ego_motion"]
        return out
