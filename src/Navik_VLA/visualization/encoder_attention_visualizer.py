"""DINO-style image-encoder spatial attention map visualizer for TensorBoard."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from Navik_VLA.nn.models.vision_encoders import encode_spatial_features

# 5-stop Viridis-inspired RGB colormap [5, 3] in [0, 1] for pure-PyTorch rendering.
_VIRIDIS_STOPS = torch.tensor(
    [
        [0.267, 0.005, 0.329],
        [0.230, 0.322, 0.546],
        [0.128, 0.567, 0.551],
        [0.369, 0.789, 0.383],
        [0.993, 0.906, 0.144],
    ],
    dtype=torch.float32,
)


class EncoderAttentionVisualizer:
    """Renders DINO-style multi-head/spatial attention overlays for the vision encoder.

    Produces a horizontal strip ``[Input RGB | Mean Attention | Peak-1 | Peak-2 | Peak-3]``
    of shape ``[3, H, 5 * W]`` in ``[0, 1]`` for TensorBoard logging.
    """

    def __init__(self, num_heads: int = 3, blend_alpha: float = 0.65) -> None:
        self.num_heads = num_heads
        self.blend_alpha = blend_alpha

    @staticmethod
    def colorize(heatmap: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        """Convert a ``[H_f, W_f]`` map to ``[3, H, W]`` Viridis RGB in ``[0, 1]``."""
        low = heatmap.min()
        span = (heatmap.max() - low).clamp(min=1e-6)
        normed = ((heatmap - low) / span).clamp(0.0, 1.0)
        resized = F.interpolate(
            normed.unsqueeze(0).unsqueeze(0), size=target_hw, mode="bicubic", align_corners=False
        )[0, 0].clamp(0.0, 1.0)
        stops = _VIRIDIS_STOPS.to(resized.device)
        scaled = resized * (stops.size(0) - 1)
        idx_low = scaled.long().clamp(max=stops.size(0) - 2)
        frac = (scaled - idx_low.float()).unsqueeze(-1)
        rgb = stops[idx_low] * (1.0 - frac) + stops[idx_low + 1] * frac  # [H, W, 3]
        return rgb.permute(2, 0, 1).contiguous()  # [3, H, W]

    @torch.no_grad()
    def compute_attention_maps(self, spatial: torch.Tensor) -> list[torch.Tensor]:
        """Compute global + multi-head spatial self-attention maps from ``[C, H_f, W_f]``.

        Splits channels into ``num_heads`` head groups, uses each head's highest-norm
        spatial token as the query (plus the global mean token), and computes scaled
        dot-product attention over all ``H_f * W_f`` patches.
        """
        c, h_f, w_f = spatial.shape
        tokens = spatial.flatten(1).t()  # [N, C]
        n = tokens.size(0)
        temperature = 8.0

        # Global mean-token attention over patches [H_f, W_f].
        global_q = F.normalize(tokens.mean(dim=0, keepdim=True), dim=-1)  # [1, C]
        keys = F.normalize(tokens, dim=-1)  # [N, C]
        mean_attn = torch.softmax((global_q @ keys.t()) * temperature, dim=-1).view(h_f, w_f)
        maps = [mean_attn]

        # Split channels into heads and query from distinct spatial peak tokens.
        head_dim = max(1, c // self.num_heads)
        norms = tokens.norm(dim=-1)  # [N]
        top_indices = torch.topk(norms, k=min(self.num_heads, n)).indices.tolist()
        for head_idx in range(self.num_heads):
            start = head_idx * head_dim
            end = c if head_idx == self.num_heads - 1 else min(c, start + head_dim)
            h_tokens = F.normalize(tokens[:, start:end], dim=-1)  # [N, d_h]
            q_idx = top_indices[head_idx % len(top_indices)]
            q = h_tokens[q_idx : q_idx + 1]  # [1, d_h]
            attn = torch.softmax((q @ h_tokens.t()) * temperature, dim=-1).view(h_f, w_f)
            maps.append(attn)
        return maps

    @torch.no_grad()
    def render_panel(self, vision: torch.nn.Module, image: torch.Tensor) -> torch.Tensor | None:
        """Render ``[3, H, (2 + num_heads) * W]`` attention overlay panel on CPU."""
        if image.dim() == 3:
            image = image.unsqueeze(0)
        img = image[:1]  # [1, 3, H, W]
        spatial = encode_spatial_features(vision, img)[0].detach().float().cpu()  # [C, H_f, W_f]

        rgb = img[0].detach().float().cpu()  # [3, H, W]
        rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-6)
        target_hw = (rgb.size(1), rgb.size(2))

        panels = [rgb]
        for attn_map in self.compute_attention_maps(spatial):
            heat = self.colorize(attn_map, target_hw)  # [3, H, W]
            blended = (1.0 - self.blend_alpha) * rgb + self.blend_alpha * heat
            panels.append(blended.clamp(0.0, 1.0))
        return torch.cat(panels, dim=2)
