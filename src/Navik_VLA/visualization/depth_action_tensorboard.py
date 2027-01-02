"""TensorBoard visual diagnostics for debugging depth-action consistency after every epoch."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch
from torch import nn

from Navik_VLA.data.generation.geometry_encoding import decode_depth
from Navik_VLA.nn.models.consistency.depth_action_consistency import DepthActionConsistency
from Navik_VLA.visualization.epoch.depth_action_moving_logger import DepthActionMovingLogger
from Navik_VLA.visualization.epoch.depth_action_static_logger import DepthActionStaticLogger
from Navik_VLA.visualization.epoch.depth_figure_plotter import DepthFigurePlotter

_figure_to_chw = DepthFigurePlotter.figure_to_chw
_colorize_depth = DepthFigurePlotter.colorize_depth
_pick_vis_frames = DepthFigurePlotter.pick_vis_frames


class DepthActionTensorBoardLogger:
    """Logs depth maps, projected robot movement, overlays, and residual curves to TensorBoard."""

    MAX_VIS_FRAMES = 4

    def log_epoch(
        self,
        writer: Any,
        epoch: int,
        model: nn.Module,
        consistency: DepthActionConsistency,
        batch: dict[str, Any] | None,
        *,
        device: torch.device | None = None,
        amp_dtype: torch.dtype | None = None,
    ) -> None:
        """Run a lightweight eval pass on sample 0 and emit depth-action debug figures and scalars."""
        if writer is None or model is None or consistency is None or batch is None:
            return
        if "joint_states" not in batch or "future_geometry" not in batch or "future_valid" not in batch:
            return
        vp = getattr(model, "meanflow_visual_predictor", None)
        if vp is None or not getattr(getattr(vp, "targets", None), "has_depth", False):
            return

        target_device = device if device is not None else next(model.parameters()).device
        was_training = model.training
        model.eval()
        try:
            pred_actions, pred_raw = self._forward_sample(model, vp, batch, target_device, amp_dtype)
            if pred_raw is None:
                return
            num_cams = len(consistency.rigs)
            total_frames = int(batch["future_geometry"].size(1))
            per_cam = total_frames // max(num_cams, 1)
            if per_cam <= 0:
                return
            height, width = int(batch["future_geometry"].shape[-2]), int(batch["future_geometry"].shape[-1])
            depth_slice = vp.targets.slice("depth")
            pred_depth_all = decode_depth(pred_raw[0, :, depth_slice].float()).view(num_cams, per_cam, 1, height, width).to(target_device)
            gt_geom = batch["future_geometry"][:1].to(target_device).float()
            gt_valid = batch["future_valid"][:1].to(target_device).float()
            gt_depth_all = (decode_depth(gt_geom[:, :, :1]) * gt_valid).view(num_cams, per_cam, 1, height, width)

            if "future_frames" in batch:
                mean = torch.tensor(model.config.img_mean, device=target_device, dtype=torch.float32).view(1, 3, 1, 1)
                std = torch.tensor(model.config.img_std, device=target_device, dtype=torch.float32).view(1, 3, 1, 1)
                gt_rgb_all = (batch["future_frames"][:1].to(target_device).float()[0] * std + mean).clamp(0.0, 1.0).view(num_cams, per_cam, 3, height, width)
            else:
                gt_rgb_all = torch.zeros(num_cams, per_cam, 3, height, width, device=target_device)

            joint_states = batch["joint_states"][:1].to(target_device).float()
            offsets = batch["joint_offsets"][:1].to(target_device).float() if "joint_offsets" in batch else None
            depth_now_all = batch["depth_now"][:1].to(target_device).float() if "depth_now" in batch else None
            actions_u = pred_actions[:1].float().to(target_device) * consistency.action_std.float() + consistency.action_mean.float()
            if consistency.action_mode == "delta":
                actions_u = joint_states[:, :1, :] + torch.cumsum(actions_u * consistency.action_scale.float(), dim=1)

            usable_frames = [f for f in range(per_cam) if consistency.action_step(f) < consistency.chunk_size]
            if not usable_frames:
                return
            q_now = joint_states[0:1, 0]
            for c, rig in enumerate(consistency.rigs):
                if rig.mount == "moving" and depth_now_all is not None:
                    self._log_moving_camera(
                        writer, epoch, consistency, c, rig, usable_frames, actions_u, offsets,
                        joint_states, q_now, gt_rgb_all[c], gt_depth_all[c], pred_depth_all[c], depth_now_all[0, c],
                    )
                else:
                    self._log_static_camera(
                        writer, epoch, consistency, rig, usable_frames, actions_u, offsets,
                        joint_states, q_now, gt_rgb_all[c], gt_depth_all[c], pred_depth_all[c],
                    )
            writer.add_scalar("depth_action_debug/consistency_weight", float(consistency.scale()), epoch)
            writer.add_scalar("depth_action_debug/consistency_steps", float(int(consistency.steps)), epoch)
        finally:
            if was_training:
                model.train()

    @staticmethod
    def _forward_sample(model: nn.Module, vp: Any, batch: dict[str, Any], device: torch.device, amp_dtype: torch.dtype | None):
        b_images = batch["images"][:1].to(device)
        b_ids = batch["input_ids"][:1].to(device)
        b_attn = batch["attention_mask"][:1].to(device)
        b_states = batch["states"][:1].to(device)
        b_img_mask = batch["image_mask"][:1].to(device) if "image_mask" in batch else None
        calibration = (
            {"intrinsics": batch["intrinsics"][:1].to(device), "cam_to_ego": batch["cam_to_ego"][:1].to(device)}
            if "intrinsics" in batch and "cam_to_ego" in batch
            else None
        )
        ctx_amp = torch.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype is not None and device.type in ("cuda", "mps") else nullcontext()
        with torch.no_grad(), ctx_amp:
            _, action_hiddens, visual_context_emb, wv_queries = model(
                images=b_images, input_ids=b_ids, attention_mask=b_attn, states=b_states,
                image_mask=b_img_mask, calibration=calibration,
            )
            pred_actions = model.sample_actions(action_hiddens) if action_hiddens is not None else batch["actions"][:1].to(device)
            if pred_actions is None:
                pred_actions = batch["actions"][:1].to(device)
            if pred_actions.ndim == 4:
                pred_actions = pred_actions[:, 0]
            expected_dim = int(batch["joint_states"].size(-1))
            if pred_actions.size(-1) > expected_dim:
                from Navik_VLA.data.datasets.embodiment_slots import EmbodimentSlots

                if pred_actions.size(-1) >= EmbodimentSlots.UNIFIED_DIM and expected_dim == 16:
                    start, stop = EmbodimentSlots.slice_for("bimanual_panda", int(pred_actions.size(-1)))
                    pred_actions = pred_actions[..., start:stop]
                elif pred_actions.size(-1) >= EmbodimentSlots.UNIFIED_DIM and expected_dim == 14:
                    start, stop = EmbodimentSlots.slice_for("aloha", int(pred_actions.size(-1)))
                    pred_actions = pred_actions[..., start:stop]
                else:
                    pred_actions = pred_actions[..., :expected_dim]
            ctx_emb = visual_context_emb if visual_context_emb is not None else (wv_queries if wv_queries is not None else action_hiddens)
            if ctx_emb is None:
                return pred_actions, None
            from Navik_VLA.nn.models.visual_prediction.observed_frame import last_observed_frame

            total_frames = int(batch["future_geometry"].size(1))
            height, width = int(batch["future_geometry"].shape[-2]), int(batch["future_geometry"].shape[-1])
            pred_raw = vp.predict_future_frames(
                height, width, ctx_emb, num_frames=total_frames,
                world_video_query_hiddens=wv_queries, present_frame=last_observed_frame(b_images, b_img_mask),
            )
            return pred_actions, pred_raw

    def _log_static_camera(self, writer, epoch, consistency, rig, usable_frames, actions_u, offsets, joint_states, q_now, gt_rgb, gt_depth, pred_depth) -> None:
        DepthActionStaticLogger.log(
            writer, epoch, consistency, rig, usable_frames, actions_u, offsets,
            joint_states, q_now, gt_rgb, gt_depth, pred_depth, max_vis_frames=self.MAX_VIS_FRAMES,
        )

    def _log_moving_camera(self, writer, epoch, consistency, cam_idx, rig, usable_frames, actions_u, offsets, joint_states, q_now, gt_rgb, gt_depth, pred_depth, depth_now) -> None:
        DepthActionMovingLogger.log(
            writer, epoch, consistency, cam_idx, rig, usable_frames, actions_u, offsets,
            joint_states, q_now, gt_rgb, gt_depth, pred_depth, depth_now, max_vis_frames=self.MAX_VIS_FRAMES,
        )
