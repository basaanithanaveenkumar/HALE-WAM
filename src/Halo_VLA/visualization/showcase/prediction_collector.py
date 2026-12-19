"""Runs the model on one sample and gathers what the animation shows."""

from __future__ import annotations

import torch

from Halo_VLA.data_gen.geometry_encoding import depth_to_display
from Halo_VLA.models.halo_vla import HaloVLM
from Halo_VLA.models.visual_prediction.observed_frame import last_observed_frame
from Halo_VLA.visualization.showcase.frame_sampler import sample_frames_with_steps
from Halo_VLA.visualization.showcase.image_conversion import to_rgb
from Halo_VLA.visualization.showcase.prediction import ShowcasePrediction
from Halo_VLA.visualization.text_generation import generate_text, readable_answer

ASSISTANT_PREFIX = "<|im_start|>assistant\n"


class PredictionCollector:
    """Turns a dataset batch into a :class:`ShowcasePrediction`.

    Args:
        model: a model in eval mode; without a world model no frames are predicted.
        tokenizer: the dataset's tokenizer.
        device: where the model lives.
    """

    def __init__(self, model: HaloVLM, tokenizer, device: torch.device, *, generate_text: bool = True) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.generate_text = generate_text  # False: skip the caption loop, sample actions directly

    @torch.no_grad()
    def collect(
        self, batch: dict, index: int, footnote: str, steps: int | None = None, seconds: float | None = None
    ) -> ShowcasePrediction:
        """Predict the answer, the actions and the future frames of ``batch[index]``.

        Args:
            batch: a collated dataset batch.
            index: the sample in the batch.
            footnote: provenance line for the animation.
            steps: MeanFlow steps per frame; the model's own setting when ``None``.
            seconds: where the moment sits in its episode.
        """
        # 1. Cut the prompt after the assistant header, so the model has to write the answer.
        full = self.tokenizer.decode(batch["input_ids"][index].tolist(), skip_special_tokens=False)
        prompt = full[: full.rfind(ASSISTANT_PREFIX) + len(ASSISTANT_PREFIX)]
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        ids = encoded["input_ids"].to(self.device)  # [1, S]
        mask = encoded["attention_mask"].to(self.device)  # [1, S]
        images = batch["images"][index : index + 1].to(self.device)  # [1, T, 3, H, W]
        states = batch["states"][index : index + 1].to(self.device)
        image_mask = batch["image_mask"][index : index + 1].to(self.device)
        question = readable_answer(
            prompt.split("<|im_start|>user\n")[-1].split("<|im_end|>")[0].replace("<image>", "").replace("<state>", "")
        )
        if "Task:" in question:  # video datasets wrap the task in a prompt template; show the task
            question = question.split("Task:")[-1].split("\n")[0].strip()

        # 2. Sample every future frame, keeping the picture after each MeanFlow step.
        sampling, future = self._sample_frames(batch, index, images, ids, mask, states, image_mask, steps)

        # 3. Generate the answer, which also samples the action chunk. With captions off,
        #    sample the actions from the same <halo_action> state without the token loop.
        if self.generate_text:
            predicted_answer, actions = generate_text(
                self.model, self.tokenizer, images, ids, mask, states, max_new_tokens=96, device=self.device
            )
            if actions is None:  # the reply had no <halo_action>; sample from the known layout
                actions = self._sample_actions(images, ids, mask, states, image_mask)
        else:
            predicted_answer, actions = "", self._sample_actions(images, ids, mask, states, image_mask)

        # 4. Only real action steps are data; the rest of the batch row is padding.
        valid = batch["action_mask"][index].bool()
        true_actions = batch["actions"][index][valid].float().cpu().numpy() if valid.any() else None
        predicted = None
        if true_actions is not None and actions is not None:
            predicted = actions[0, -1].float().cpu().numpy()[: len(true_actions)]

        observed = int(image_mask[0].sum())
        num_cameras = max(1, int(getattr(getattr(self.model, "config", None), "num_cameras", 1)))
        return ShowcasePrediction(
            instruction=question,
            context=[to_rgb(images[0, t]) for t in range(observed)],
            state=batch["states"][index, 0].float().cpu().numpy(),
            seconds=seconds,
            future=future,
            sampling=sampling,
            predicted_answer=predicted_answer or "(no output)",
            true_actions=true_actions,
            predicted_actions=predicted,
            footnote=footnote,
            num_cameras=num_cameras,
        )

    def _sample_actions(self, images, ids, mask, states, image_mask):
        """Action chunk from the ``<halo_action>`` state, without the caption loop.

        Mirrors the training sequence before the discrete ``<act_*>`` tokens: the world-video
        placeholders followed by ``<halo_action>``. The flow action head reads the decoder state
        at ``<halo_action>``, so no captions need to be generated first.
        """
        cfg = getattr(self.model, "config", None)
        action_id = getattr(cfg, "action_token_id", None)
        if action_id is None or not hasattr(self.model, "sample_actions"):
            return None
        extra = []
        world_id = getattr(cfg, "world_video_token_id", None)
        if world_id is not None:
            extra.extend([int(world_id)] * int(getattr(cfg, "num_visual_predict_frames", 0)))
        extra.append(int(action_id))
        extra = ids.new_tensor(extra).unsqueeze(0).expand(ids.size(0), -1)
        ids = torch.cat([ids, extra], dim=1)
        mask = torch.cat([mask, mask.new_ones(mask.size(0), extra.size(1))], dim=1)
        _, action_hiddens, _, _ = self.model(
            images=images, input_ids=ids, attention_mask=mask, states=states, image_mask=image_mask
        )
        if action_hiddens is None:
            return None
        return self.model.sample_actions(action_hiddens)

    def _sample_frames(self, batch, index, images, ids, mask, states, image_mask, steps):
        """``(sampling path per frame, recorded frames)``; both empty without a world model."""
        recorded_rgb = batch.get("future_frames")
        recorded_geom = batch.get("future_geometry")
        vp = self.model.meanflow_visual_predictor
        if vp is None or (recorded_rgb is None and recorded_geom is None):
            return [], []
        num_frames = (recorded_rgb if recorded_rgb is not None else recorded_geom).shape[1]
        _, _, context_embedding, queries = self.model(
            images=images, input_ids=ids, attention_mask=mask, states=states, image_mask=image_mask
        )
        if context_embedding is None:
            context_embedding = self.model.encode_visual_context_from_past_vit(images, image_mask=image_mask)
        snapshots = sample_frames_with_steps(
            vp,
            context_embedding,
            last_observed_frame(images, image_mask),
            num_frames=num_frames,
            num_steps=steps,
            queries=queries,
            show_depth=vp.targets.has_depth,
        )
        frames = snapshots[0].shape[1]
        sampling = [[to_rgb(snapshot[0, f]) for snapshot in snapshots] for f in range(frames)]
        if vp.targets.has_depth and not vp.targets.has_rgb and recorded_geom is not None:
            mean, std = vp.config.img_mean, vp.config.img_std
            gt_vis = [to_rgb(depth_to_display(recorded_geom[index : index + 1, f, :1], mean, std)[0]) for f in range(frames)]
            return sampling, gt_vis
        if recorded_rgb is not None:
            return sampling, [to_rgb(recorded_rgb[index, f]) for f in range(frames)]
        return sampling, []
