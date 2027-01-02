"""Accuracy of a trained model over the episode: actions, text and predicted frames."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from Navik_VLA.evaluation.benchmark.droid_episode import DroidEpisode
from Navik_VLA.nn.models.navik_vla import NavikVLM
from Navik_VLA.visualization.showcase.image_conversion import IMAGE_MEAN, IMAGE_STD


class EpisodeScorer:
    """Scores a model on the samples it was trained on, so these are measures of fit.

    * action error: sampled chunk against the recorded one, in the dataset's units;
    * text accuracy: share of next tokens predicted correctly with the true text as input;
    * PSNR of the predicted future frames, on RGB values in ``[0, 1]``.

    Args:
        episode: the data.
        device: where the model lives.
        batch_size: samples per forward pass.
        noise_seeds: the action and frame heads start from noise; results average over these.
    """

    def __init__(
        self,
        episode: DroidEpisode,
        device: torch.device,
        batch_size: int = 8,
        noise_seeds: Sequence[int] = (0, 1, 2),
    ) -> None:
        self.episode, self.device = episode, device
        self.batch_size, self.noise_seeds = batch_size, tuple(noise_seeds)

    @staticmethod
    def action_errors(predicted: torch.Tensor, batch: dict) -> tuple[float, float, int]:
        """Sums of squared and absolute errors over real steps, and the number of values."""
        horizon = min(predicted.size(1), batch["actions"].size(1))
        difference = predicted[:, :horizon] - batch["actions"][:, :horizon]  # [B, T, A]
        real = batch["action_mask"][:, :horizon].bool().unsqueeze(-1).expand_as(difference)
        values = difference[real]
        return float(values.pow(2).sum()), float(values.abs().sum()), int(values.numel())

    @staticmethod
    def _unit_rgb(frames: torch.Tensor) -> torch.Tensor:
        mean = frames.new_tensor(IMAGE_MEAN).view(3, 1, 1)
        std = frames.new_tensor(IMAGE_STD).view(3, 1, 1)
        return (frames * std + mean).clamp(0, 1)

    @torch.no_grad()
    def score(
        self, model: NavikVLM, action_steps: Sequence[int], frame_steps: Sequence[int]
    ) -> dict:
        """All measures; ``action_steps`` / ``frame_steps`` are the sampler step counts to try."""
        squared = {k: 0.0 for k in action_steps}
        absolute = dict(squared)
        counts = dict.fromkeys(action_steps, 0)
        frame_error = {k: [] for k in frame_steps}
        correct = tokens = 0
        model.eval()
        for batch in self.episode.batches(self.batch_size, self.device):
            logits, hiddens, context, queries = model(
                images=batch["images"],
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                states=batch["states"],
                image_mask=batch.get("image_mask"),
            )
            # 1. Next-token accuracy; logits of the text start after the image tokens.
            prefix = logits.size(1) - batch["input_ids"].size(1)
            guess = logits[:, prefix:-1].argmax(-1)  # [B, L-1]
            target = batch["labels"][:, 1:]  # [B, L-1]
            counted = target != -100
            correct += int((guess[counted] == target[counted]).sum())
            tokens += int(counted.sum())
            # 2. Actions, for every step count and noise seed.
            for seed in self.noise_seeds:
                for steps in action_steps:
                    torch.manual_seed(seed)
                    chunks = model.sample_actions(hiddens, num_steps=steps)  # [B, n, chunk, A]
                    s, a, n = self.action_errors(chunks.flatten(1, 2), batch)
                    squared[steps] += s
                    absolute[steps] += a
                    counts[steps] += n
            # 3. Future frames, one noise seed (they cost far more than actions).
            recorded = batch.get("future_frames")
            if recorded is None or model.meanflow_visual_predictor is None:
                continue
            if not model.meanflow_visual_predictor.targets.has_rgb:
                continue  # a depth/normal world model has no picture to compare with the video
            truth = self._unit_rgb(recorded)  # [B, F, 3, H, W]
            for steps in frame_steps:
                torch.manual_seed(self.noise_seeds[0])
                predicted = model.predict_visual_future(
                    batch["images"],
                    context,
                    num_frames=recorded.size(1),
                    world_video_query_hiddens=queries,
                    num_ode_steps=steps,
                    image_mask=batch.get("image_mask"),
                )["rgb"]
                error = (self._unit_rgb(predicted) - truth[:, : predicted.size(1)]).pow(2)
                frame_error[steps] += error.flatten(1).mean(1).tolist()
        psnr = {
            k: float((-10.0 * torch.log10(torch.tensor(v).clamp_min(1e-10))).mean())
            for k, v in frame_error.items()
            if v
        }
        return {
            "action_mse": {k: squared[k] / counts[k] for k in action_steps},
            "action_mae": {k: absolute[k] / counts[k] for k in action_steps},
            "text_token_accuracy": correct / max(tokens, 1),
            "frame_psnr_db": psnr,
            "samples": len(self.episode),
        }
