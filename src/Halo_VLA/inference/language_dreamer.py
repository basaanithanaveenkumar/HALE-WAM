"""Dream the continuation of a text: the next words and the next pictures."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image

from Halo_VLA.dataloader.language_dataset import (
    LanguageDatasetConfig,
    LanguageSampleBuilder,
)
from Halo_VLA.exceptions import ModelStateError
from Halo_VLA.inference.generation import generate
from Halo_VLA.inference.model_loader import load_model


@dataclass
class Dream:
    """What the model dreamed for one text.

    Attributes:
        text: the dreamed continuation, as words.
        frames: the dreamed pictures of the next chunks, in order (text typed on white).
    """

    text: str
    frames: list[Image.Image]


class LanguageDreamer:
    """Loads a checkpoint trained with ``--dataset language`` and dreams from a text.

    The input is built exactly as in training: a blank white picture, the text, and the
    ``<halo_world_video>`` slots. One forward pass over it gives the slot states the MeanFlow
    world model turns into pictures; greedy decoding after the slots gives the words.

    Args:
        checkpoint: path of a training checkpoint ``.pt``.
        device: torch device to run on.
        data_config: how the training data was built (picture size, normalisation, chunk size).
    """

    def __init__(self, checkpoint: str, device: torch.device, data_config: LanguageDatasetConfig | None = None):
        self.device = device
        self.model, self.config = load_model(checkpoint, device)
        if self.model.meanflow_visual_predictor is None:
            raise ModelStateError("this checkpoint has no world model: train with model.world_model.enabled")
        self.num_frames = self.model.meanflow_visual_predictor.num_predict_frames
        self.cfg = data_config or LanguageDatasetConfig(
            img_size=self.config.img_size, num_predict_frames=self.num_frames
        )
        self.samples = LanguageSampleBuilder(self.cfg)

    @torch.no_grad()
    def dream(self, text: str, max_new_tokens: int = 64) -> Dream:
        """Dream the continuation of ``text``."""
        tokenizer = self.samples.tokenizer

        # 1. The input, as in training: blank picture, text, slots.
        prompt = self.samples.prompts.prompt(text)
        encoding = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        images = self.samples.blank_frame().to(self.device).view(1, 1, 3, self.cfg.img_size, self.cfg.img_size)
        states = torch.zeros(1, 1, self.config.state_dim, device=self.device)

        # 2. One pass: the slot states are the queries of the world model. It draws the next pictures.
        _, _, context, queries = self.model(images, input_ids, attention_mask, states)
        future = self.model.predict_visual_future(
            images, context, num_frames=self.num_frames, world_video_query_hiddens=queries
        )
        if "rgb" not in future:
            raise ModelStateError("language dreaming draws pictures: the model must have world_model.targets [rgb]")
        frames = future["rgb"][0]  # [p, 3, H, W]

        # 3. The words: greedy decoding after the slots.
        new_ids, _ = generate(self.model, tokenizer, images, input_ids, attention_mask, states,
                              max_new_tokens=max_new_tokens)
        return Dream(text=tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
                     frames=[self._to_picture(frame) for frame in frames])

    def _to_picture(self, frame: torch.Tensor) -> Image.Image:
        """Undo the input normalisation of a ``[3, H, W]`` frame and return it as a picture."""
        mean = torch.tensor(self.cfg.img_mean, device=frame.device).view(3, 1, 1)
        std = torch.tensor(self.cfg.img_std, device=frame.device).view(3, 1, 1)
        pixels = ((frame * std + mean).clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(pixels)
