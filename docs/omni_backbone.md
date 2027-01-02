# The LFM3-Omni-2B backbone

`LiquidAI/LFM3-Omni-2B` is an any-to-any checkpoint: a vision tower, a multi-modal projector and a
hybrid language decoder in one model. HALE-WAM can use it whole (`llm_backbone: lfm3-omni-2b`)
instead of pairing its own encoder with a text LLM. This page covers what changes, how to turn it
on, the lifting switch, and the measured smoke checks.

## What changes

| | built-in / text-LLM path | Omni path |
|---|---|---|
| vision | HALE-WAM encoder (`vit`, `siglip`, `fastvit_t8`, ...) | Omni `vision_tower` |
| projector | HALE-WAM `image_projector` (trainable) | Omni `multi_modal_projector` (trainable) |
| decoder | built-in transformer or a text LLM | Omni decoder + LM head |
| tokenizer | cosmo2 / LLM tokenizer + VLA tokens | Omni tokenizer + VLA tokens |
| image tokens | encoder patch count | `(H*W) / downsample_factor^2` |

`Lfm3OmniDecoder` (`src/Navik_VLA/models/omni/lfm3_omni_decoder.py`) implements the same three
methods the rest of `NavikVLM` needs - `encode_images`, `embed_text`, `forward` - plus `project_in`
and `from_llm` bridges to `emb_dim` for the action and world-model heads. `NavikVLM` builds no
`vit_vision_encoder` and no `image_projector` in this mode.

```mermaid
flowchart LR
  IMG["images"] --> TOWER["Omni vision_tower<br/>(patchify + merge)"]
  TOWER --> PROJ["Omni multi_modal_projector"]
  PROJ --> SEQ["sequence, width 2048"]
  TXT["token ids"] --> EMB["Omni embeddings"] --> SEQ
  ST["states"] --> UP["to_llm"] --> SEQ
  SEQ --> DEC["Omni hybrid decoder"]
  DEC --> LOG["LM head"]
  DEC --> DOWN["from_llm<br/>2048 -> emb_dim"]
  DOWN --> ACT["action head"]
  DOWN --> DIT["world model"]
```

## Turn it on

```yaml
# configs/examples/llm_lfm3_omni_2b.yaml
model:
  llm:
    backbone: lfm3-omni-2b
    dtype: bfloat16          # float32 on CPU for a smoke test
    use_lora: true           # needs the finetune extra (peft)
```

```bash
hale-wam-train --config configs/examples/llm_lfm3_omni_2b.yaml --max_steps 20
```

The Omni checkpoint ships custom modelling code (`auto_map`), so the loader passes
`trust_remote_code=True`; `llm_trust_remote_code: null` (the default) enables it automatically for
`lfm3-*` names. `transformers>=5.21` is required by the checkpoint and the model reports its own
vocabulary size, which the universal token registry (`config/tokens.py`) extends with
`<image>`, `<halo_action>`, `<state>`, `<halo_world_video>` and `<act_0>..<act_{bins-1}>`.

## Lifting in Omni mode

By default Omni keeps its native path: **no lifting**, even if `lifting.type` is set. That is
deliberate - the checkpoint was pretrained with that projector and swapping the feature layout
before it should be an explicit choice.

To lift before the projector (task 18):

```yaml
model:
  vision:
    lifting: {type: depth_warp, resolution: [12, 12, 4]}
  llm:
    backbone: lfm3-omni-2b
    omni_allow_lifting_before_projector: true
```

The lifter receives the *un-merged* vision features `(B, N_cam, 1024, H, W)`, returns a BEV map,
and the decoder re-groups that map into the projector's `downsample_factor x downsample_factor`
patches before `multi_modal_projector`. `lifting/*` metrics appear in TensorBoard as in the
non-Omni path. See [`lifting.md`](lifting.md).

`num_tokens_per_image` follows `img_size` in both modes, so the sequence length stays aligned.

## Measured smoke checks

CPU, `.venv` with `transformers 5.26.0`, `llm_finetune: frozen`, 64 px images:

```
LFM3-Omni-2B load                          158 s cold / 9 s warm (weights cached)
hidden size 2048, vision width 1024, patch 16, merge 2, downsample 2
no lifting, 64 px     encode (1, 4, 2048)       config says 4 tokens/image
lifting 1,  64 px     config says 9 tokens/image, forward ok, 8 lifting metrics
NavikVLM forward       logits (1, 3, 125044), mapped hidden (1, 3, 64)
```

These are shape and wiring checks, not quality results: no training step was run, so nothing is
claimed about accuracy.

## Limits

* Full fine-tuning a 2B multimodal checkpoint is out of scope for one GPU; LoRA is the intended
  setting. `peft` is required (`pip install -e '.[finetune]'`).
* The Omni vision tower is frozen unless `vision.freeze_encoder: false` is set explicitly.
* Omni's processor expects its own normalisation; the wrapper converts the dataset's ImageNet
  statistics to `[-1, 1]` at the boundary, but no data-augmentation parity with the Omni
  pre-training recipe is claimed.
* The audio and speech paths of Omni are not used; only vision + text are wired to the VLA.
