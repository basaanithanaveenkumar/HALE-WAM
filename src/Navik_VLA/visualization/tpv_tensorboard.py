"""TensorBoard logging orchestrator for image-encoder attention and TPV-only 3D diagnostics."""

from __future__ import annotations

from typing import Any

import torch

from Navik_VLA.nn.models.vision_encoders import encode_spatial_features
from Navik_VLA.visualization.encoder_attention_visualizer import EncoderAttentionVisualizer
from Navik_VLA.visualization.tpv_3d_renderer import Tpv3DRenderer
from Navik_VLA.visualization.tpv_feature_analyzer import TpvFeatureAnalyzer


class TpvTensorBoardLogger:
    """Logs image-encoder attention maps and TPV-lifter-only diagnostics to TensorBoard.

    TPV diagnostics are emitted **only** when ``model.spatial_lifter.triplane_mode`` is ``True``
    (i.e. ``tpvformer`` lifter). Image-encoder attention maps are logged whenever
    ``model.vit_vision_encoder`` is present.
    """

    def __init__(self) -> None:
        self.attn_viz = EncoderAttentionVisualizer()
        self.analyzer = TpvFeatureAnalyzer()
        self.renderer = Tpv3DRenderer()

    @staticmethod
    def _select_image(batch: dict[str, Any]) -> torch.Tensor | None:
        if "images" not in batch:
            return None
        images = batch["images"]
        if images.dim() == 5:
            frame_idx = -1
            if "image_mask" in batch and batch["image_mask"] is not None:
                valid_count = int(batch["image_mask"][0].sum().item())
                if valid_count > 0:
                    frame_idx = valid_count - 1
            return images[:, frame_idx]  # [B, 3, H, W]
        return images  # [B, 3, H, W]

    @staticmethod
    def _select_calibration(batch: dict[str, Any], batch_size: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if "intrinsics" in batch and "cam_to_ego" in batch:
            return batch["intrinsics"][:batch_size, :1], batch["cam_to_ego"][:batch_size, :1]
        return None, None

    @staticmethod
    def _normalize_rgb(img: torch.Tensor) -> torch.Tensor:
        rgb = img.detach().float().cpu()
        return (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-6)

    def log_epoch(self, writer: Any, epoch: int, model: torch.nn.Module, batch: dict[str, Any] | None) -> None:
        """Log encoder attention maps and (when ``triplane_mode``) full TPV diagnostics."""
        if writer is None or model is None or batch is None:
            return
        img_batch = self._select_image(batch)
        if img_batch is None:
            return
        vision = getattr(model, "vit_vision_encoder", None)
        if vision is None:
            return

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                attn_panel = self.attn_viz.render_panel(vision, img_batch[:1])
            if attn_panel is not None:
                writer.add_image("epoch/encoder_attention", attn_panel, epoch, dataformats="CHW")

            lifter = getattr(model, "spatial_lifter", None)
            if lifter is None or not getattr(lifter, "triplane_mode", False):
                return

            b = min(img_batch.size(0), 4)
            intrinsics, cam_to_ego = self._select_calibration(batch, b)
            with torch.no_grad():
                spatial = encode_spatial_features(vision, img_batch[:b])
                lift_out = lifter(
                    spatial.unsqueeze(1), intrinsics=intrinsics, cam_to_ego=cam_to_ego
                )
                if not lift_out.planes:
                    return
                planes = {k: v.detach().float().cpu() for k, v in lift_out.planes.items()}

                # Blank-input positional-prior check on sample 0.
                blank_img = torch.zeros_like(img_batch[:1])
                b_int = intrinsics[:1] if intrinsics is not None else None
                b_ext = cam_to_ego[:1] if cam_to_ego is not None else None
                blank_spatial = encode_spatial_features(vision, blank_img)
                blank_out = lifter(blank_spatial.unsqueeze(1), intrinsics=b_int, cam_to_ego=b_ext)
                blank_planes = (
                    {k: v.detach().float().cpu() for k, v in blank_out.planes.items()}
                    if blank_out.planes
                    else None
                )

            rgb_vis = self._normalize_rgb(img_batch[0])

            # 1. Per-plane 2D sanity checks: Joint PCA, Indep PCA, L2 Norm, Cross-Plane Cos, K-Means.
            joint_pca, indep_pca = self.analyzer.joint_and_indep_pca(planes, sample_idx=0)
            l2_norms = self.analyzer.l2_norm_maps(planes, sample_idx=0)
            cos_maps, _ = self.analyzer.cross_plane_cosine(planes, sample_idx=0)
            kmeans_maps = self.analyzer.kmeans_maps(planes, sample_idx=0)

            writer.add_image("epoch/tpv_planes", self.renderer.render_heatmap_strip(rgb_vis, l2_norms), epoch, dataformats="CHW")
            writer.add_image("epoch/tpv_joint_pca", self.renderer.render_rgb_strip(rgb_vis, joint_pca), epoch, dataformats="CHW")
            writer.add_image("epoch/tpv_indep_pca", self.renderer.render_rgb_strip(rgb_vis, indep_pca), epoch, dataformats="CHW")
            writer.add_image("epoch/tpv_cross_plane_cos", self.renderer.render_heatmap_strip(rgb_vis, cos_maps, fixed_range=(-1.0, 1.0)), epoch, dataformats="CHW")
            writer.add_image("epoch/tpv_kmeans", self.renderer.render_rgb_strip(rgb_vis, kmeans_maps), epoch, dataformats="CHW")

            # 2. TPV 3D & Cross-Plane Diagnostics: Intersecting 3D planes & Volumetric Z-sweep.
            writer.add_image("epoch/tpv_3d_intersect", self.renderer.render_intersecting_3d_planes(joint_pca), epoch, dataformats="CHW")
            slices, max_d, std_d = self.analyzer.volumetric_sweep(planes, sample_idx=0)
            writer.add_image("epoch/tpv_volumetric_sweep", self.renderer.render_volumetric_sweep(rgb_vis, slices, max_d, std_d), epoch, dataformats="CHW")

            # 3. Collapse, RankMe, BEV-laziness, Height-D ratio & Batch Similarity Matrix.
            scalars, spectra = self.analyzer.compute_scalars_and_spectra(planes, blank_planes=blank_planes)
            for tag, val in scalars.items():
                writer.add_scalar(tag, val, epoch)
            writer.add_image("epoch/tpv_svd_spectrum", self.renderer.render_svd_spectrum(spectra), epoch, dataformats="CHW")

            sim_mat = self.analyzer.batch_similarity_matrix(planes)
            if sim_mat is not None:
                writer.add_image("epoch/tpv_batch_sim_matrix", self.renderer.render_similarity_matrix(sim_mat), epoch, dataformats="CHW")

            # 4. 2D <-> 3D Gradient Saliency (receptive field alignment check).
            sal_panel = self.renderer.render_gradient_saliency(
                vision,
                lifter,
                img_batch[:1],
                intrinsics=intrinsics[:1] if intrinsics is not None else None,
                cam_to_ego=cam_to_ego[:1] if cam_to_ego is not None else None,
            )
            if sal_panel is not None:
                writer.add_image("epoch/tpv_gradient_saliency", sal_panel, epoch, dataformats="CHW")
        finally:
            if was_training:
                model.train()


@torch.no_grad()
def build_tpv_epoch_panel(model: torch.nn.Module, batch: dict | None) -> torch.Tensor | None:
    """Backward-compatible helper: render ``[Input RGB | TPV XY | TPV XZ | TPV YZ]`` L2 norm panel."""
    if batch is None or "images" not in batch:
        return None
    lifter = getattr(model, "spatial_lifter", None)
    vision = getattr(model, "vit_vision_encoder", None)
    if lifter is None or vision is None or not getattr(lifter, "triplane_mode", False):
        return None
    img = TpvTensorBoardLogger._select_image(batch)
    if img is None:
        return None
    intrinsics, cam_to_ego = TpvTensorBoardLogger._select_calibration(batch, 1)
    was_training = model.training
    model.eval()
    try:
        spatial = encode_spatial_features(vision, img[:1])
        lift_out = lifter(spatial.unsqueeze(1), intrinsics=intrinsics, cam_to_ego=cam_to_ego)
    finally:
        if was_training:
            model.train()
    if not lift_out.planes:
        return None
    planes = {k: v.detach().float().cpu() for k, v in lift_out.planes.items()}
    l2_norms = TpvFeatureAnalyzer().l2_norm_maps(planes, sample_idx=0)
    rgb_vis = TpvTensorBoardLogger._normalize_rgb(img[0])
    return Tpv3DRenderer().render_heatmap_strip(rgb_vis, l2_norms)
