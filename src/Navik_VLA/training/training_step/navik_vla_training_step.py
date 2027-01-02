"""Cross-entropy loss on the text portion of the sequence."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from Navik_VLA.data.generation.geometry_encoding import decode_depth
from Navik_VLA.nn.models.molora_adapter import MoLoRAAdapter

from .step_output import StepOutput


def compute_language_loss(logits, labels, num_prepended):
    """
    Cross-entropy loss on the text portion of the sequence.

    Args:
        logits:        [B, total_len, vocab_size]
        labels:        [B, seq_len]       (−100 for masked positions)
        num_prepended: int - number of image-patch tokens prepended
    """
    # The logits for text tokens start after the prepended image patches.
    # Shift by 1 for next-token prediction: predict token t+1 from position t.
    text_logits = logits[:, num_prepended:-1, :]  # [B, seq_len-1, V]
    target = labels[:, 1:]                         # [B, seq_len-1]

    # Truncate to the shorter of the two (in case of length mismatch)
    min_len = min(text_logits.size(1), target.size(1))
    text_logits = text_logits[:, :min_len, :]
    target = target[:, :min_len]

    loss = F.cross_entropy(
        text_logits.reshape(-1, text_logits.size(-1)),
        target.reshape(-1),
        ignore_index=-100,
    )
    return loss


class NavikVLATrainingStep(nn.Module):
    """``forward(batch) -> StepOutput``: the model forward **and** the three losses.

    Why a module: ``NavikVLM.compute_flow_loss`` and ``compute_visual_prediction_loss`` use the
    action-decoder and DiT parameters. Called outside ``forward`` they are invisible to
    DistributedDataParallel, which then cannot tell used from unused parameters (hangs or
    "marked ready twice" errors as soon as a branch is skipped, e.g. a batch without future
    frames). Wrapping the whole step makes ``DDP(step)`` see every parameter use.

    The single-process path uses the same module, so local and distributed training compute
    exactly the same losses.

    Args:
        model: the ``NavikVLM``.
        action_loss_weight: weight of the flow-matching action loss.
        visual_loss_weight: weight of the visual (DiT) prediction loss.
        ssim_weight, temporal_weight: visual sub-loss weights.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        action_loss_weight: float = 1.0,
        visual_loss_weight: float = 1.0,
        ssim_weight: float = 0.1,
        temporal_weight: float = 0.05,
        consistency: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.consistency = consistency  # depth-action consistency (models/consistency), optional
        self.action_loss_weight = action_loss_weight
        self.visual_loss_weight = visual_loss_weight
        self.ssim_weight = ssim_weight
        self.temporal_weight = temporal_weight

    def forward(self, batch: dict) -> StepOutput:
        """``batch``: the collated dict already on the right device (``images``, ``input_ids``,
        ``attention_mask``, ``labels``, ``actions``, ``action_mask``, ``states`` and optionally
        ``image_mask`` / ``future_frames``)."""
        model = self.model
        images, input_ids = batch["images"], batch["input_ids"]
        calibration = None
        if "intrinsics" in batch and "cam_to_ego" in batch:
            calibration = {"intrinsics": batch["intrinsics"], "cam_to_ego": batch["cam_to_ego"]}

        # Forward pass with NaN sanitization
        logits, action_hiddens, visual_context_emb, world_video_query_hiddens = model(
            images=images,
            input_ids=input_ids,
            attention_mask=batch["attention_mask"],
            states=batch["states"],
            image_mask=batch.get("image_mask"),
            calibration=calibration,
        )

        # Branchless NaN sanitization avoids per-micro-step cudaStreamSynchronize stalls.
        logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)

        # Everything before the text (the image patches): read from the shapes, so any prefix
        # (connector query counts, pretrained encoders' token counts) is handled.
        num_prepended = logits.size(1) - input_ids.size(1)
        lang = compute_language_loss(logits, batch["labels"], num_prepended)
        if getattr(model.config, "action_decoding", "flow") == "tokens":
            act, action_estimate = batch["actions"].new_zeros(()), None
        elif self.consistency is not None:  # also keep the clean action chunk the head implies
            act, action_estimate = model.compute_flow_loss(
                action_hiddens,
                batch["actions"],
                batch["action_mask"],
                return_estimate=True,
                action_dim_mask=batch.get("action_dim_mask"),
            )
        else:
            act = model.compute_flow_loss(
                action_hiddens,
                batch["actions"],
                batch["action_mask"],
                action_dim_mask=batch.get("action_dim_mask"),
            )


        vis, vis_sub = model.compute_visual_prediction_loss(
            images,
            batch.get("image_mask"),
            visual_context_emb,
            world_video_query_hiddens=world_video_query_hiddens,
            future_frames=batch.get("future_frames"),
            future_geometry=batch.get("future_geometry"),
            future_valid=batch.get("future_valid"),
            ssim_weight=self.ssim_weight,
            temporal_weight=self.temporal_weight,
            future_optical_flow=batch.get("future_optical_flow"),
            future_ego_motion=batch.get("future_ego_motion"),
            future_all_camera_ego_motion=batch.get("future_all_camera_ego_motion"),
            future_dino_targets=batch.get("future_dino_targets"),
            future_depth_residual=batch.get("future_depth_residual"),
            action_hiddens=action_hiddens,
        )


        total = lang + self.action_loss_weight * act + self.visual_loss_weight * vis
        if getattr(model.config, "llm_molora_enabled", False):
            bal_loss, z_loss = MoLoRAAdapter.collect_aux_losses(model)
            bal_weight = float(getattr(model.config, "llm_molora_balance_loss_weight", 0.01))
            z_weight = float(getattr(model.config, "llm_molora_z_loss_weight", 0.001))
            if bal_loss is not None:
                total = total + bal_weight * bal_loss
                vis_sub["molora_balance_loss"] = bal_loss.detach()
            if z_loss is not None:
                total = total + z_weight * z_loss
                vis_sub["molora_z_loss"] = z_loss.detach()
        if self.consistency is not None:
            weighted, details = self._consistency(batch, vis_sub, action_estimate)
            total = total + weighted
            vis_sub["loss_depth_action"] = weighted.new_tensor(details.get("consistency", 0.0))
            vis_sub["depth_action_weight"] = weighted.new_tensor(details.get("consistency_weight", 0.0))
            for key, value in details.items():  # disagreement in cm, per camera
                if key.endswith("mean_abs_residual_cm"):
                    vis_sub[f"depth_action_{key.replace('/', '_')}"] = weighted.new_tensor(value)
        vis_sub.pop("depth_estimate", None)  # tensors for the consistency term, not scalars to log
        vis_sub.pop("estimate_rows", None)
        vis_sub.pop("estimate_frames", None)
        vis_sub.pop("ego_motion_pred", None)
        vis_sub.pop("all_camera_ego_motion_pred", None)
        for key, value in getattr(model, "last_lifting_metrics", {}).items():
            vis_sub[key] = value
        return StepOutput(total=total, lang=lang, act=act, vis=vis, vis_sub=vis_sub,
                          action_hiddens=action_hiddens)

    def _consistency(self, batch: dict, vis_sub: dict, action_estimate) -> tuple[torch.Tensor, dict]:
        """The depth-action term from the world model's clean depth estimate and the action head's
        clean chunk. Skipped (zero) when a batch has no depth estimate or no action token."""
        zero = batch["images"].new_zeros(())
        if action_estimate is None or "depth_estimate" not in vis_sub or "joint_states" not in batch:
            return zero, {}
        cameras = getattr(self.model.config, "world_model_num_cameras", None) or getattr(
            self.model.config, "num_cameras", 1
        )
        frames = vis_sub["estimate_frames"]
        per_camera = frames // cameras
        index = vis_sub["estimate_rows"]  # into batch * frames
        rows = torch.stack([index // frames, (index % frames) // per_camera, (index % frames) % per_camera], dim=1)
        estimate, flow_time = action_estimate
        expected_j = int(self.consistency.action_std.numel())
        if estimate.size(-1) != expected_j:
            from Navik_VLA.data.datasets.embodiment_slots import EmbodimentSlots

            embodiment = "bimanual_panda" if expected_j == 16 else "aloha"  # match 16-DoF Panda vs 14-DoF ALOHA
            start, stop = EmbodimentSlots.slice_for(embodiment, int(estimate.size(-1)))
            if stop - start != expected_j:
                start = 0
            estimate = estimate[:, :, start : start + expected_j]  # [B, chunk, J]
        batch_size = batch["images"].size(0)
        height, width = batch["future_geometry"].shape[-2:]
        depth_true = decode_depth(batch["future_geometry"][:, :, :1]) * batch["future_valid"]  # [B, C * p, 1, H, W]
        return self.consistency(
            decode_depth(vis_sub["depth_estimate"]),
            rows,
            estimate,
            flow_time,
            batch["joint_states"],
            batch["depth_now"],
            depth_true.view(batch_size, cameras, per_camera, 1, height, width),
            offsets=batch.get("joint_offsets"),
        )

