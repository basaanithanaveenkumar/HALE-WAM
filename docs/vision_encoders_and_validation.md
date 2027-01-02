# Vision encoders, validation and trainable-only optimisation

These bring Navik-VLA to parity with Hale-VLM. Together with DDP / WebDataset
(`docs/distributed.md`) and pretrained LLM backbones (`docs/llm_backbone.md`), the VLA now has
every training feature the VLM has.

| Hale-VLM | Navik-VLA |
|---|---|
| `vision.encoder: siglip \| clip \| local` (+ freeze, partial freeze) | `--vision_encoder vit \| siglip \| clip` or any registered builder |
| `model.llm.backbone` + LoRA / full / frozen | `--llm_backbone` + `--llm_finetune` |
| `VLMEvaluator` / metrics at eval epochs | `VLAEvaluator`: `--val_fraction`, `--eval_every` |
| `VLMTrainer`: optimiser over trainable parameters only | `AdamW` over `requires_grad` parameters only |
| DDP, WebDataset | `--nproc`, `--webdataset*` |

## Vision encoder

Encoders ship in two groups, selected by `--vision_encoder`:

**Hugging Face towers** (`models/vision_encoders/hf_vision_encoder.py`)

| name | what it is | token width | tokens at 224 px | parameters | trained by default |
|---|---|---|---|---|---|
| `siglip` | `google/siglip-base-patch16-224` | 768 | 196 | 92.9M | no (frozen) |
| `siglip2` | `google/siglip2-base-patch16-224` | 768 | 196 | 92.9M | no (frozen) |
| `clip` | `openai/clip-vit-base-patch16` | 768 | 197 (class token + 196 patches) | 85.8M | no (frozen) |
| `dinov2_small` | `facebook/dinov2-small` | 384 | 257 (class token + 256 patches) | 22.06M | no (frozen) |
| `dinov2_base` | `facebook/dinov2-base` | from checkpoint | from checkpoint | from checkpoint | no (frozen) |
| `internvit_300m` | `OpenGVLab/InternViT-300M-448px-V2_5` | from checkpoint | from checkpoint (448 px native) | from checkpoint | no (frozen) |

**timm backbones** (`models/vision_encoders/timm_vision_encoder.py`, needs `pip install -e '.[spatial]'`)

| name | what it is | width | tokens at 64 px / 224 px | parameters (measured) | trained by default |
|---|---|---|---|---|---|
| `fastvit_t8` | `fastvit_t8`, hybrid conv + attention | 384 | 4 / 49 | 3.17M | yes (small) |
| `fastvit_sa12` | `fastvit_sa12` | 512 | 4 / 49 | 10.41M | yes |
| `convnext_tiny` | `convnext_tiny` | 768 | 4 / 49 | 27.82M | yes |
| `eva02_tiny` | `eva02_tiny_patch14_224` | 192 | 4 / 256 | 5.50M | yes |

Plus the built-in `vit` (default): the `VisTransformer`, trained from scratch, 512 wide, 196 tokens
at 224 px, 10.0M parameters.

The Hugging Face rows' token counts come from one dummy image; `vit`, `siglip` and `clip` widths
were measured with `examples/vision_encoder_plugin.py`, and every builder that cannot state its
shape is measured the same way by the factory. The count matters because the language loss offsets
text positions by it.

timm encoders use `features_only=True`, so they also expose a 2D feature map
`(B, C, Hf, Wf)`, which is what the optional [spatial lifting](lifting.md) stage consumes.
Hugging Face towers expose the same map through `forward_spatial()`; the built-in ViT reshapes its
patch tokens. `encode_spatial_features(encoder, images)` returns it for any registered encoder.

```bash
hale-wam-train --vision_encoder siglip                       # google/siglip-base-patch16-224, frozen
hale-wam-train --vision_encoder clip --no-vision_freeze      # fine-tune CLIP ViT-B/16
hale-wam-train --vision_encoder siglip --vision_model_id google/siglip-large-patch16-384 --img_size 384
```

* `vit` (default): the built-in `VisTransformer`, trained from scratch, unchanged.
* `siglip` / `clip`: pretrained Hub towers (`--vision_model_id` to change the repo). The VLA
  datasets normalise with ImageNet statistics; the encoder re-normalises to its own statistics
  (read from the repo's image processor), so pretrained features are not distorted. `img_size`
  must equal the tower's native resolution (checked when the model is built).
* Pretrained encoders are frozen by default (`--no-vision_freeze` trains them); a frozen encoder
  stays in eval mode under `model.train()` (no dropout, fixed BatchNorm statistics).
* The encoder's token width sets the image projector's input, and its token count sets
  `num_image_tokens_per_image`. Both are read from the encoder (measured with a dummy forward
  when its builder does not state them), so other patch sizes and class tokens stay correct.

### Add an encoder without editing the package

Any name registered in `models/vision_encoders/vision_encoder_registry.py` is a valid
`vision_encoder`, in the CLI, in a YAML run config and in `NavikVLMConfig`. A builder is a
function `(config, freeze) -> (encoder, info)`; return `info=None` and the factory measures the
token width and count with one dummy forward, exactly as it does for SigLIP.

`examples/vision_encoder_plugin.py` does this end to end with a pretrained plain ViT
(`google/vit-base-patch16-224-in21k`, 768 wide, 197 tokens):

```python
class HubVisionTower(nn.Module):
    """Any transformers vision tower, re-normalised to the VLA's dataset statistics."""

    def __init__(self, model_id: str, img_size: int, freeze: bool) -> None:
        super().__init__()
        from transformers import AutoImageProcessor, AutoModel
        self.model = AutoModel.from_pretrained(model_id)
        # ...check the native image size, precompute scale/shift, freeze if asked...

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=images * self.scale + self.shift).last_hidden_state.float()


def build_tower(config, freeze):
    return HubVisionTower(config.vision_model_id, config.img_size, freeze), None


VISION_ENCODERS.register_module(name="vit-in21k", module=build_tower)
```

Then `--vision_encoder vit-in21k --vision_model_id google/vit-base-patch16-224-in21k` works, in the
CLI, in a YAML run config and in `NavikVLMConfig`. Register the builder before the model is
constructed (an `import` in your launch script is enough); the name is checked when
`build_vision_encoder` runs, and an unknown name raises with the list of registered encoders.

## Validation

```bash
hale-wam-train ... --val_fraction 0.05 --eval_every 1 --eval_max_batches 50
```

`--val_fraction` holds out a fixed random share of the training samples (same on every rank and
on resume; the WebDataset fingerprint includes it). After every `--eval_every` epochs rank 0 runs
`training.VLAEvaluator` with the unwrapped model:

* `val/loss_total`, `val/loss_lang`, `val/loss_act`, `val/loss_vis`;
* actions sampled with the flow decoder (Euler, `--eval_flow_steps`) against the ground truth on
  unpadded steps: `val/action_l1` (+ `_t1.._t3`), `val/action_mse`, `val/action_rmse`,
  `val/chunk_acc_{0.05,0.10,0.20}`, `val/pred_smoothness` vs `val/target_smoothness`.

The metrics are logged and written to TensorBoard.

Two fixes came with this:

* `src/Navik_VLA/metrics` used absolute `Navik_VLA.metrics.*` imports, which fail on the import path
  the training script sets up; it now uses relative imports.
* `TrajectorySmoothnessMetric` sliced `a[t]` as `a[:, :-1]` instead of `a[:, :-2]`, so it crashed
  on any trajectory of 3+ steps. It now computes true second differences (regression test: a
  quadratic trajectory gives exactly 4).

## Trainable-only optimisation

`AdamW` receives only parameters with `requires_grad` (and gradient clipping only touches those),
so frozen encoders and frozen / LoRA-adapted LLM weights get no optimiser state. Resuming a
checkpoint written before this change keeps its weights and restarts the optimiser moments, with
a warning.
