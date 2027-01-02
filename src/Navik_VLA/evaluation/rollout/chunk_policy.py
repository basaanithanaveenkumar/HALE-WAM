"""Turn a trained checkpoint into a robot policy: observation in, action chunk out."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.data.action_tokens.action_tokenizer import ActionTokenizer
from Navik_VLA.data.datasets.droid_dataset.droid_config import DROIDConfig
from Navik_VLA.data.datasets.droid_dataset.droid_prompt import DroidPromptMixin
from Navik_VLA.data.datasets.droid_dataset.frame_store import FrameStore
from Navik_VLA.data.datasets.droid_dataset.joint_scaler import JointScaler
from Navik_VLA.data.datasets.eo_dataset import eo_collate_fn
from Navik_VLA.evaluation.action_token_decoder import ActionTokenDecoder


class ChunkPolicy(DroidPromptMixin):
    """Predict the next ``action_chunk_size`` joint targets.

    The model input is built with the training code's own prompt, scaling and collate
    functions, so a rollout sees exactly the format it was trained on.

    ``decoding`` picks the output: ``flow`` samples the flow-matching head; ``tokens`` writes
    RT-2-style action tokens after ``<halo_action>`` and decodes them with ``action_tokenizer``
    (the dataset's ``meta/action_tokens.json``). ``None`` takes ``tokens`` for a model trained
    with tokens only and ``flow`` otherwise.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        stats_path: str | Path,
        *,
        num_history: int = 3,
        frame_stride: int = 5,
        max_seq_len: int = 256,
        device: torch.device | str = "cpu",
        tokenizer=None,
        decoding: str | None = None,
        action_tokenizer: ActionTokenizer | None = None,
    ) -> None:
        self.model = model.eval()
        self.device = torch.device(device)
        self.num_history, self.frame_stride = num_history, frame_stride
        config = model.config
        trained = getattr(config, "action_decoding", "flow")
        self.decoding = decoding or ("tokens" if trained == "tokens" else "flow")
        if self.decoding == "tokens" and trained == "flow":
            raise NavikVLAConfigError("this checkpoint was trained without action tokens")
        if self.decoding == "flow" and trained == "tokens":
            raise NavikVLAConfigError("this checkpoint was trained with action tokens only")
        if self.decoding == "tokens" and action_tokenizer is None:
            raise NavikVLAConfigError("token decoding needs the dataset's action tokenizer")
        self.action_tokenizer = action_tokenizer
        self.cfg = DROIDConfig(
            data_root="",
            img_size=config.img_size,
            max_seq_len=max_seq_len,
            num_sample_frames=num_history,
            num_predict_frames=config.num_visual_predict_frames,
            action_tokens=config.uses_action_tokens if hasattr(config, "uses_action_tokens") else False,
            action_token_bins=getattr(config, "action_token_bins", 256),
        )
        self._setup_tokenizer(tokenizer)
        self.action_scaler, self.state_scaler = JointScaler.load(Path(stats_path))
        self._images = FrameStore(Path("."), config.img_size, self.cfg.img_mean, self.cfg.img_std)

    def history_indices(self, t: int) -> list[int]:
        """Which past frames the policy sees at step ``t`` (the start is repeated, as in training)."""
        return [
            max(0, t - (self.num_history - 1 - j) * self.frame_stride)
            for j in range(self.num_history)
        ]

    def batch(self, frames: Sequence[np.ndarray], state: np.ndarray, instruction: str) -> dict:
        """One-item training-format batch from all frames seen so far."""
        picked = np.stack([frames[i] for i in self.history_indices(len(frames) - 1)])
        input_ids, attention_mask, labels = self._tokenise(
            *self._build_text(instruction, self.num_history)
        )
        item = {
            "images": self._images.normalise(picked),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "actions": torch.zeros(1, len(self.action_scaler.mean)),  # unused at inference
            "action_mask": torch.zeros(1, dtype=torch.long),
            "states": torch.from_numpy(self.state_scaler.normalise(state[None])),
            "state_mask": torch.ones(1, dtype=torch.long),
            "num_images": self.num_history,
            "pad_token_id": self.pad_token_id,
        }
        return eo_collate_fn([item])

    @torch.no_grad()
    def act(self, frames: Sequence[np.ndarray], state: np.ndarray, instruction: str) -> np.ndarray:
        """Joint targets ``[chunk_size, D]`` in recorded units."""
        batch = self.batch(frames, state, instruction)
        batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        if self.decoding == "tokens":
            return self._act_with_tokens(batch)
        _, action_hiddens, _, _ = self.model(
            images=batch["images"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            states=batch["states"],
            image_mask=batch.get("image_mask"),
        )
        chunk = self.model.sample_actions(action_hiddens)[0, 0]  # [chunk_size, D]
        return self.action_scaler.denormalise(chunk.cpu().numpy())

    def _act_with_tokens(self, batch: dict) -> np.ndarray:
        """Write ``steps x D`` action tokens after ``<halo_action>`` and decode them."""
        config = self.model.config
        # the prompt ends at <halo_action>: the training reply's end-of-turn is cut off
        ids = batch["input_ids"][0]
        end = int((ids == config.action_token_id).nonzero()[-1]) + 1
        steps, values = config.resolved_action_token_steps, self.action_tokenizer.num_values
        bins = ActionTokenDecoder(self.model, self.action_vocab).decode(
            batch["images"],
            batch["input_ids"][:, :end],
            batch["attention_mask"][:, :end],
            batch["states"],
            steps * values,
            batch.get("image_mask"),
        )
        # tokens are of the recorded actions, so no joint scaling is undone here
        return self.action_tokenizer.decode(bins.view(steps, values).numpy())
