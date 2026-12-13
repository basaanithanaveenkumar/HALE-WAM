"""A fourth vision encoder without editing the package: a pretrained plain ViT, plugged in.

    python examples/vision_encoder_plugin.py

Halo-VLA ships three vision encoders: the built-in ``vit`` (trained from scratch), and the
pretrained ``siglip`` / ``clip`` towers. All three are entries in one registry,
``models/vision_encoders/vision_encoder_registry.py``, and this script adds a fourth from
outside the package: ``vit-in21k``, a plain ViT pretrained on ImageNet-21k
(``google/vit-base-patch16-224-in21k``), which returns a class token plus 196 patch tokens.

The point is the seam, not this particular tower. A builder is a function
``(config, freeze) -> (encoder, info)``; return ``info=None`` and the factory measures the token
count with one dummy forward, so the projector and the language loss stay correct.

What to look for in the output:

* ``vit`` is 512 wide with 196 tokens and 0 pretrained weights (it is trained here);
* ``siglip`` is 768 wide with 196 tokens and loads ~93M frozen parameters;
* ``vit-in21k`` is 768 wide with 197 tokens (the extra one is the class token) and loads
  ~86M frozen parameters;
* the full VLA then builds and runs a forward pass with the plugged-in encoder, unchanged.
"""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn

from Halo_VLA.config import HaloVLMConfig
from Halo_VLA.models.halo_vla import HaloVLM
from Halo_VLA.models.vision_encoders import VISION_ENCODERS, build_vision_encoder

#: Statistics the VLA datasets normalise images with (same constants as ``HFVisionEncoder``).
DATASET_MEAN = (0.485, 0.456, 0.406)
DATASET_STD = (0.229, 0.224, 0.225)

#: The repo this example plugs in.
VIT_IN21K = "google/vit-base-patch16-224-in21k"


class HubVisionTower(nn.Module):
    """Any ``transformers`` vision tower, re-normalised to the VLA's ImageNet statistics.

    The built-in ``HFVisionEncoder`` only knows SigLIP and CLIP. This wrapper asks
    ``AutoModel`` for whatever architecture the repo declares, so a new tower needs no code in
    the package. Images arrive normalised with :data:`DATASET_MEAN` / :data:`DATASET_STD`; the
    scale and shift discovered here convert them to the tower's own statistics.

    Args:
        model_id: Hub repo or local path of a vision tower.
        img_size: input resolution of the VLA; must equal the tower's native resolution.
        freeze: keep the tower's weights fixed (and in eval mode).
    """

    def __init__(self, model_id: str, img_size: int, freeze: bool) -> None:
        super().__init__()
        from transformers import AutoImageProcessor, AutoModel  # lazy: optional dependency

        # 1. Load the tower and refuse an image size it was not trained for.
        self.model = AutoModel.from_pretrained(model_id)
        native = int(self.model.config.image_size)
        if native != img_size:
            raise ValueError(f"{model_id} expects {native}px images, img_size={img_size}")
        # 2. Find the normalisation the tower was trained with (ViT: mean/std 0.5).
        proc = AutoImageProcessor.from_pretrained(model_id)
        mean, std = proc.image_mean, proc.image_std
        # 3. Precompute x_enc = x_data * scale + shift, so the datasets can keep their own stats.
        scale = torch.tensor(DATASET_STD) / torch.tensor(std)
        shift = (torch.tensor(DATASET_MEAN) - torch.tensor(mean)) / torch.tensor(std)
        self.register_buffer("scale", scale.view(1, 3, 1, 1), persistent=False)
        self.register_buffer("shift", shift.view(1, 3, 1, 1), persistent=False)
        # 4. Freeze if asked; a frozen tower must stay in eval mode under model.train().
        self.frozen = freeze
        if freeze:
            self.model.requires_grad_(False)
            self.model.eval()

    @property
    def output_dim(self) -> int:
        """Token width the projector has to accept."""
        return int(self.model.config.hidden_size)

    def train(self, mode: bool = True) -> HubVisionTower:
        super().train(mode)
        if self.frozen:
            self.model.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # Re-normalise, run the tower at its own dtype, return fp32 tokens (B, tokens, width).
        pixel_values = images * self.scale + self.shift
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            return self.model(pixel_values=pixel_values.to(self.model.dtype)).last_hidden_state.float()


def build_vit_in21k(config, freeze: bool) -> tuple[nn.Module, None]:
    """Registry builder: ``None`` means "measure the token width and count with a dummy image"."""
    return HubVisionTower(config.vision_model_id or VIT_IN21K, config.img_size, freeze), None


def describe(name: str, config: HaloVLMConfig) -> None:
    """Build one encoder through the factory and print what it contributes."""
    encoder, info = build_vision_encoder(config)
    total = sum(p.numel() for p in encoder.parameters())
    trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    state = "trained here" if trainable == total else "frozen"
    print(
        f"  {name:11s} width {info.output_dim:4d}  tokens {info.num_tokens:3d}  "
        f"{total / 1e6:6.1f}M parameters ({state})"
    )


def main() -> None:
    from transformers import logging as transformers_logging

    transformers_logging.set_verbosity_error()  # keep the output about this seam, not the loader

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model_id", default=VIT_IN21K, help="repo of the plugged-in tower")
    args = parser.parse_args()

    # A registry entry is just a name and a builder. Register it before any config is validated.
    VISION_ENCODERS.register_module(name="vit-in21k", module=build_vit_in21k)

    print("1. the built-in encoders and the plugged-in one (all at 224 px)")
    describe("vit", HaloVLMConfig())
    describe("siglip", HaloVLMConfig(vision_encoder="siglip"))
    describe("vit-in21k", HaloVLMConfig(vision_encoder="vit-in21k", vision_model_id=args.model_id))

    print("2. the whole VLA with the plugged-in encoder, one forward pass")
    config = HaloVLMConfig(vision_encoder="vit-in21k", vision_model_id=args.model_id)
    model = HaloVLM(config).eval()
    ids = torch.tensor(
        [[config.image_token_id, 1, 2, config.action_token_id, config.state_token_id, 3,
          config.world_video_token_id]]
    )
    with torch.no_grad():
        logits, action_h, _, world_h = model(
            torch.randn(1, 1, 3, config.img_size, config.img_size), ids, torch.ones_like(ids),
            torch.randn(1, 1, config.state_dim),
        )
    print(
        f"  logits {tuple(logits.shape)}  action hidden {tuple(action_h.shape)}  "
        f"world-video hidden {tuple(world_h.shape)}  image tokens/image {config.vision_num_tokens}"
    )


if __name__ == "__main__":
    main()
