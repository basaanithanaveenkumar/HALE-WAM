"""Runs the model on one sample and gathers what the animation shows."""

from __future__ import annotations

import torch

from Navik_VLA.data.generation.geometry_encoding import depth_to_display
from Navik_VLA.nn.models.navik_vla import NavikVLM
from Navik_VLA.nn.models.visual_prediction.observed_frame import last_observed_frame
from Navik_VLA.visualization.showcase.frame_sampler import sample_frames_and_depth_with_steps
from Navik_VLA.visualization.showcase.image_conversion import to_rgb
from Navik_VLA.visualization.showcase.prediction import ShowcasePrediction
from Navik_VLA.visualization.text_generation import generate_text, readable_answer

ASSISTANT_PREFIX = "<|im_start|>assistant\n"


class PredictionCollector:
    """Turns a dataset batch into a :class:`ShowcasePrediction`."""

    def __init__(self, model: NavikVLM, tokenizer, device: torch.device, *, generate_text: bool = True) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.generate_text = generate_text

    @torch.no_grad()
    def collect(
        self, batch: dict, index: int, footnote: str, steps: int | None = None, seconds: float | None = None
    ) -> ShowcasePrediction:
        """Predict the answer, actions, and future RGB/depth frames of ``batch[index]``."""
        full = self.tokenizer.decode(batch["input_ids"][index].tolist(), skip_special_tokens=False)
        prompt = full[: full.rfind(ASSISTANT_PREFIX) + len(ASSISTANT_PREFIX)]
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        ids = encoded["input_ids"].to(self.device)
        mask = encoded["attention_mask"].to(self.device)
        images = batch["images"][index : index + 1].to(self.device)
        states = batch["states"][index : index + 1].to(self.device)
        image_mask = batch["image_mask"][index : index + 1].to(self.device)
        question = readable_answer(
            prompt.split("<|im_start|>user\n")[-1].split("<|im_end|>")[0].replace("<image>", "").replace("<state>", "")
        )
        if "Task:" in question:
            question = question.split("Task:")[-1].split("\n")[0].strip()

        # Append <halo_world_video> * F and <halo_action> placeholders so forward passes match training.
        cfg = getattr(self.model, "config", None)
        query_ids, query_mask = self._with_special_queries(ids, mask, cfg)

        sampling, future, sampling_depth, gt_depth = self._sample_frames(
            batch, index, images, query_ids, query_mask, states, image_mask, steps
        )

        dim_mask = batch.get("action_dim_mask")
        if dim_mask is not None:
            dim_mask = dim_mask[index : index + 1].to(self.device)
        if self.generate_text:
            predicted_answer, actions = generate_text(
                self.model, self.tokenizer, images, ids, mask, states, max_new_tokens=96, device=self.device
            )
            if actions is None:
                actions = self._sample_actions(images, query_ids, query_mask, states, image_mask, action_dim_mask=dim_mask)
        else:
            predicted_answer, actions = "", self._sample_actions(images, query_ids, query_mask, states, image_mask, action_dim_mask=dim_mask)

        valid = batch["action_mask"][index].bool()
        true_actions = batch["actions"][index][valid].float().cpu().numpy() if valid.any() else None
        predicted = None
        if true_actions is not None and actions is not None:
            predicted = actions[0, -1].float().cpu().numpy()[: len(true_actions)]

        observed = int(image_mask[0].sum())
        num_cameras = max(1, int(getattr(cfg, "num_cameras", 1)))
        st_row = batch["states"][index]
        if "state_mask" in batch and batch["state_mask"][index].any():
            st_valid = st_row[batch["state_mask"][index].bool()].float().cpu().numpy()
            curr_state = st_valid[-1]
        else:
            st_valid = st_row.float().cpu().numpy()
            curr_state = st_valid[-1]
        dim_mask = (
            batch["action_dim_mask"][index].float().cpu().numpy()
            if "action_dim_mask" in batch and batch["action_dim_mask"] is not None
            else None
        )
        return ShowcasePrediction(
            instruction=question,
            context=[to_rgb(images[0, t]) for t in range(observed)],
            state=curr_state,
            seconds=seconds,
            future=future,
            sampling=sampling,
            predicted_answer=predicted_answer or "(no output)",
            true_actions=true_actions,
            predicted_actions=predicted,
            footnote=footnote,
            num_cameras=num_cameras,
            sampling_depth=sampling_depth,
            gt_depth=gt_depth,
            action_dim_mask=dim_mask,
            state_history=st_valid,
            horizon_seconds=float(getattr(cfg, "prediction_horizon_seconds", 3.0) or 3.0),
            history_horizon_seconds=float(getattr(cfg, "history_horizon_seconds", 1.0) or 1.0),
        )

    @staticmethod
    def _with_special_queries(ids: torch.Tensor, mask: torch.Tensor, cfg) -> tuple[torch.Tensor, torch.Tensor]:
        extra = []
        world_id = getattr(cfg, "world_video_token_id", None)
        if world_id is not None:
            extra.extend([int(world_id)] * int(getattr(cfg, "num_visual_predict_frames", 0)))
        action_id = getattr(cfg, "action_token_id", None)
        if action_id is not None:
            extra.append(int(action_id))
        if not extra:
            return ids, mask
        extra_t = ids.new_tensor(extra).unsqueeze(0).expand(ids.size(0), -1)
        return torch.cat([ids, extra_t], dim=1), torch.cat([mask, mask.new_ones(mask.size(0), extra_t.size(1))], dim=1)

    def _sample_actions(self, images, ids, mask, states, image_mask, action_dim_mask=None):
        """Sample the action chunk from the ``<halo_action>`` hidden state."""
        cfg = getattr(self.model, "config", None)
        if getattr(cfg, "action_token_id", None) is None or not hasattr(self.model, "sample_actions"):
            return None
        _, action_hiddens, _, _ = self.model(
            images=images, input_ids=ids, attention_mask=mask, states=states, image_mask=image_mask
        )
        if action_hiddens is None:
            return None
        return self.model.sample_actions(action_hiddens, action_dim_mask=action_dim_mask)

    def _sample_frames(self, batch, index, images, ids, mask, states, image_mask, steps):
        """Return ``(rgb_paths, gt_rgb, depth_paths, gt_depth)`` with separate RGB and depth."""
        recorded_rgb = batch.get("future_frames")
        recorded_geom = batch.get("future_geometry")
        vp = self.model.meanflow_visual_predictor
        if vp is None or (recorded_rgb is None and recorded_geom is None):
            return [], [], None, None
        num_frames = (recorded_rgb if recorded_rgb is not None else recorded_geom).shape[1]
        _, action_hiddens, context_embedding, queries = self.model(
            images=images, input_ids=ids, attention_mask=mask, states=states, image_mask=image_mask
        )
        if context_embedding is None:
            context_embedding = self.model.encode_visual_context_from_past_vit(images, image_mask=image_mask)
        rgb_snaps, depth_snaps = sample_frames_and_depth_with_steps(
            vp,
            context_embedding,
            last_observed_frame(images, image_mask),
            num_frames=num_frames,
            num_steps=steps,
            queries=queries,
            action_hiddens=action_hiddens,
        )
        frames = rgb_snaps[0].shape[1]
        sampling = [[to_rgb(snapshot[0, f]) for snapshot in rgb_snaps] for f in range(frames)]
        sampling_depth = (
            [[to_rgb(snapshot[0, f]) for snapshot in depth_snaps] for f in range(frames)]
            if depth_snaps is not None
            else None
        )
        mean, std = vp.config.img_mean, vp.config.img_std
        gt_depth = (
            [to_rgb(depth_to_display(recorded_geom[index : index + 1, f, :1], mean, std)[0]) for f in range(frames)]
            if (vp.targets.has_depth and recorded_geom is not None)
            else None
        )
        if not vp.targets.has_rgb and gt_depth is not None:
            return sampling, gt_depth, None, gt_depth
        gt_rgb = [to_rgb(recorded_rgb[index, f]) for f in range(frames)] if recorded_rgb is not None else []
        return sampling, gt_rgb, sampling_depth, gt_depth
