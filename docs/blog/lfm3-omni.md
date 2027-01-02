# LFM3-Omni-2B: no-lift default & pre-projector lifting

## Why

End-to-end Omni models already have a coupled vision tower and multimodal projector; forcing 3-D lifting by default would perturb pretrained projector inputs.

## What

`Lfm3OmniDecoder` (`src/Navik_VLA/models/omni/lfm3_omni_decoder.py`) integrates `LiquidAI/LFM3-Omni-2B` with universal special tokens, LoRA on its LFM3 decoder, and a trainable projector:
- **Default (`configs/examples/omni.yaml`):** `lifting.type: none`, `omni_allow_lifting_before_projector: false` (zero lifting).
- **Optional pre-projector lifting (`configs/examples/omni_lift.yaml`):** setting `omni_allow_lifting_before_projector: true` and `lifting.type: bevformer` inserts `SpatialLifter` between `vision_tower` and `multi_modal_projector` and logs `lifting/*` TensorBoard metrics.
