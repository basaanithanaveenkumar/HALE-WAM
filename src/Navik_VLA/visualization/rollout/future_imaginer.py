"""Ask the model for the parts a rollout does not need: future frames and a written reply."""

from __future__ import annotations

import numpy as np
import torch

from Navik_VLA.evaluation.rollout.chunk_policy import ChunkPolicy
from Navik_VLA.nn.models.visual_prediction.observed_frame import last_observed_frame
from Navik_VLA.visualization.showcase.frame_sampler import sample_frames_with_steps
from Navik_VLA.visualization.showcase.image_conversion import to_rgb
from Navik_VLA.visualization.text_generation import generate_text


class FutureImaginer:
    """Generate the future frames and the reply for one policy input."""

    def __init__(self, policy: ChunkPolicy) -> None:
        self.policy = policy

    @torch.no_grad()
    def imagine(self, batch: dict) -> tuple[list[np.ndarray], str]:
        """``(future frames, reply)`` for a one-item batch from :meth:`ChunkPolicy.batch`."""
        model, tokenizer, device = self.policy.model, self.policy.tokenizer, self.policy.device
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        inputs = {k: batch[k] for k in ("images", "states", "image_mask")}

        # Own random state: drawing noise here must not change the actions the policy samples.
        with torch.random.fork_rng():
            # 1. Future frames, conditioned exactly as in training (full prompt).
            _, _, context, queries = model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], **inputs
            )
            steps = sample_frames_with_steps(
                model.meanflow_visual_predictor,
                context,
                last_observed_frame(batch["images"], batch["image_mask"]),
                num_frames=model.config.num_visual_predict_frames,
                queries=queries,
            )
            frames = [to_rgb(frame) for frame in steps[-1][0]]

            # 2. The reply: cut the prompt after the assistant header and let the model write.
            marker = self.policy.cfg.assistant_prefix
            full = tokenizer.decode(batch["input_ids"][0].tolist(), skip_special_tokens=False)
            prompt = tokenizer(
                full[: full.rfind(marker) + len(marker)],
                return_tensors="pt",
                add_special_tokens=False,
            ).to(device)
            reply, _ = generate_text(
                model,
                tokenizer,
                batch["images"],
                prompt["input_ids"],
                prompt["attention_mask"],
                batch["states"],
                max_new_tokens=96,
                device=device,
            )
        return frames, reply
