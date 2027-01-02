"""A vision-language model read through its next-token probabilities."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from loguru import logger
from PIL import Image

from Navik_VLA.core.device import empty_cache
from Navik_VLA.core.exceptions import ModelStateError


class VlmModel:
    """Ask one question about many images and read how likely each allowed answer is.

    No text is generated: one forward pass per image gives the probability of every candidate
    first word, which is faster than writing a sentence and needs no parsing.
    """

    def __init__(self, model_id: str, device: str, batch_size: int = 8, image_size: int = 224) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from Navik_VLA.rl.vlm_reward.vlm_models import resolve_model_id

        model_id = resolve_model_id(model_id)
        logger.info("loading judge model {} on {}", model_id, device)
        try:
            # trust_remote_code: allow Hub vision-language architectures when needed.
            self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
            dtype = torch.float32 if device == "cpu" else torch.float16
            model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, trust_remote_code=True)
        except (OSError, ValueError) as error:
            raise ModelStateError(f"cannot load vision-language model {model_id!r}: {error}") from error
        self.model = model.to(device).eval()
        self.device, self.batch_size, self.image_size = device, batch_size, image_size
        # Batched next-token reading needs every prompt to end at the same position.
        self.processor.tokenizer.padding_side = "left"

    def _prompt(self, question: str) -> str:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        return self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )

    @torch.no_grad()
    def answer_probabilities(
        self, frames: Sequence[np.ndarray], question: str, answers: Sequence[str]
    ) -> np.ndarray:
        """``N`` frames -> ``[N, len(answers)]``, each row normalised over the allowed answers."""
        tokenizer = self.processor.tokenizer
        ids = [tokenizer.encode(answer, add_special_tokens=False)[0] for answer in answers]
        prompt, rows = self._prompt(question), []
        batch_size = min(self.batch_size, 2) if torch.device(self.device).type == "mps" else self.batch_size
        for start in range(0, len(frames), batch_size):
            shape = (self.image_size, self.image_size)
            batch = frames[start : start + batch_size]
            images = [Image.fromarray(f).resize(shape, Image.BILINEAR) for f in batch]
            inputs = self.processor(
                text=[prompt] * len(images),
                images=[[image] for image in images],
                return_tensors="pt",
                padding=True,
            ).to(self.device)
            logits = self.model(**inputs, logits_to_keep=1).logits[:, -1]  # [b, V]
            rows.append(torch.softmax(logits[:, ids].float(), dim=-1).cpu().numpy())
            empty_cache(self.device)
        return np.concatenate(rows) if rows else np.zeros((0, len(answers)), np.float32)
