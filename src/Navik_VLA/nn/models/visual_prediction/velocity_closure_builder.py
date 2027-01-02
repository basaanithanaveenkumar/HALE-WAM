"""CFG-enabled MeanFlow velocity closure builders for RGBFramePredictor."""

from __future__ import annotations

import torch

from Navik_VLA.nn.models.visual_prediction.mean_flow import PairVelocityFn, VelocityFn


class VelocityClosureBuilder:
    """Builds single- and joint-modality MeanFlow velocity closures with optional CFG."""

    @staticmethod
    def build_velocity_fn(
        dit: torch.nn.Module,
        cond: torch.Tensor,
        cond_null: torch.Tensor | None = None,
        guidance_scale: float = 1.0,
        highway_frames: torch.Tensor | None = None,
        context_tokens: torch.Tensor | None = None,
        num_frames: int = 1,
        repa_capture: dict[str, torch.Tensor] | None = None,
    ) -> VelocityFn:
        """Return ``u(z, r, t)`` for fixed conditioning ``cond [N, emb_dim]``."""

        def velocity(z: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            want_repa = (
                repa_capture is not None
                and dit.repa_projector is not None
                and torch.is_grad_enabled()
                and not torch._C._functorch.is_functorch_wrapped_tensor(z)
            )
            out = dit(
                z,
                r,
                cond.to(z.dtype),
                interval=t - r,
                x_highway=highway_frames,
                context_tokens=context_tokens,
                num_frames=num_frames,
                return_repa=want_repa,
            )
            if want_repa and isinstance(out, tuple):
                conditional, repa_feat = out
                repa_capture["feat"] = repa_feat
            else:
                conditional = out
            if cond_null is None or guidance_scale <= 1.0:
                return conditional
            unconditional = dit(
                z,
                r,
                cond_null.to(z.dtype),
                interval=t - r,
                x_highway=highway_frames,
                context_tokens=context_tokens,
                num_frames=num_frames,
            )
            return unconditional + guidance_scale * (conditional - unconditional)

        return velocity

    @staticmethod
    def build_pair_velocity_fn(
        dit: torch.nn.Module,
        cond: torch.Tensor,
        cond_null: torch.Tensor | None = None,
        guidance_scale: float = 1.0,
        highway_frames: torch.Tensor | None = None,
        context_tokens: torch.Tensor | None = None,
        num_frames: int = 1,
    ) -> PairVelocityFn:
        """Return joint ``u(z_spatial, z_dino, r, t) -> (u_spatial, u_dino)``."""

        def velocity(
            z_s: torch.Tensor, z_d: torch.Tensor, r: torch.Tensor, t: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            cond_s, cond_d = dit(
                z_s,
                r,
                cond.to(z_s.dtype),
                interval=t - r,
                x_dino=z_d,
                x_highway=highway_frames,
                context_tokens=context_tokens,
                num_frames=num_frames,
            )
            if cond_null is None or guidance_scale <= 1.0:
                return cond_s, cond_d
            unc_s, unc_d = dit(
                z_s,
                r,
                cond_null.to(z_s.dtype),
                interval=t - r,
                x_dino=z_d,
                x_highway=highway_frames,
                context_tokens=context_tokens,
                num_frames=num_frames,
            )
            return (
                unc_s + guidance_scale * (cond_s - unc_s),
                unc_d + guidance_scale * (cond_d - unc_d),
            )

        return velocity
