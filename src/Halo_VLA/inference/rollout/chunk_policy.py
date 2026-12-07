"""Turn a trained checkpoint into a robot policy: observation in, action chunk out."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from Halo_VLA.dataloader.droid_dataset.droid_config import DROIDConfig
from Halo_VLA.dataloader.droid_dataset.droid_prompt import DroidPromptMixin
from Halo_VLA.dataloader.droid_dataset.frame_store import FrameStore
from Halo_VLA.dataloader.droid_dataset.joint_scaler import JointScaler
from Halo_VLA.dataloader.eo_dataset import eo_collate_fn


class ChunkPolicy(DroidPromptMixin):
    """Predict the next ``action_chunk_size`` joint targets.

    The model input is built with the training code's own prompt, scaling and collate
    functions, so a rollout sees exactly the format it was trained on.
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
    ) -> None:
        self.model = model.eval()
        self.device = torch.device(device)
        self.num_history, self.frame_stride = num_history, frame_stride
        config = model.config
        self.cfg = DROIDConfig(
            data_root="",
            img_size=config.img_size,
            max_seq_len=max_seq_len,
            num_sample_frames=num_history,
            num_predict_frames=config.num_visual_predict_frames,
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
        _, action_hiddens, _, _ = self.model(
            images=batch["images"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            states=batch["states"],
            image_mask=batch.get("image_mask"),
        )
        chunk = self.model.sample_actions(action_hiddens)[0, 0]  # [chunk_size, D]
        return self.action_scaler.denormalise(chunk.cpu().numpy())
