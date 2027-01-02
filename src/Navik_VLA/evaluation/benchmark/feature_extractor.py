"""Runs a frozen model over the episode and keeps the decoder states."""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812

from Navik_VLA.core.exceptions import ModelStateError
from Navik_VLA.evaluation.benchmark.droid_episode import DroidEpisode
from Navik_VLA.evaluation.benchmark.episode_features import EpisodeFeatures
from Navik_VLA.nn.models.navik_vla import NavikVLM


class FeatureExtractor:
    """Reads the decoder's output where it enters the language head.

    Args:
        model: a trained model with its own decoder (not a pretrained LLM).
        episode: the data.
        device: where the model lives.

    Raises:
        ModelStateError: for a model without ``lm_head``.
    """

    def __init__(self, model: NavikVLM, episode: DroidEpisode, device: torch.device) -> None:
        if getattr(model, "lm_head", None) is None:
            raise ModelStateError("feature extraction needs the built-in decoder and its lm_head")
        self.model, self.episode, self.device = model, episode, device

    @torch.no_grad()
    def extract(self, batch: dict) -> dict[str, torch.Tensor]:
        """The :class:`EpisodeFeatures` fields of one batch."""
        seen: list[torch.Tensor] = []
        handle = self.model.lm_head.register_forward_pre_hook(
            lambda _, inputs: seen.append(inputs[0])
        )
        try:
            _, hiddens, _, _ = self.model(
                images=batch["images"],
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                states=batch["states"],
                image_mask=batch.get("image_mask"),
            )
        finally:
            handle.remove()
        states = seen[0]  # [B, P + L, D]
        prefix = states.size(1) - batch["input_ids"].size(1)
        mask = batch["attention_mask"].bool()  # [B, L]
        return {
            "memory": states[:, :prefix].clone(),
            "words": states[:, prefix:] * mask.unsqueeze(-1),
            "word_mask": mask,
            "state": batch["states"][:, 0],
            "action_hiddens": hiddens,
            "actions": batch["actions"],
            "action_mask": batch["action_mask"].bool(),
        }

    def extract_episode(self, batch_size: int) -> EpisodeFeatures:
        """Features of every moment. Rows are padded to a common text and action length."""
        self.model.eval()
        rows = [self.extract(b) for b in self.episode.batches(batch_size, self.device)]

        def stack(name: str) -> torch.Tensor:
            length = max(r[name].size(1) for r in rows)
            padded = []
            for row in rows:
                value = row[name]
                gap = length - value.size(1)
                spec = [0, 0] * (value.dim() - 2) + [0, gap]
                padded.append(F.pad(value, spec) if gap else value)
            return torch.cat(padded)

        names = ("memory", "words", "word_mask", "action_hiddens", "actions", "action_mask")
        stacked = {name: stack(name) for name in names}
        return EpisodeFeatures(state=torch.cat([r["state"] for r in rows]), **stacked)
