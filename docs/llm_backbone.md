# Pretrained LLM backbone for Navik-VLA

By default Navik-VLA uses its own small decoder (`token_embedding` + `causal_decoder` + `lm_head`,
512-d, cosmo2 tokenizer). `--llm_backbone <name>` replaces it with any fine-tunable LLM from
HaleBlocks' registry. That covers SmolLM2/3, Qwen2.5/3, Llama 3.x, Gemma 2/3, Phi-3.5/4-mini(-reasoning),
Mistral 7B, Granite 4.2, DeepSeek-R1-Distill and NavikDiffusionLLM causal checkpoints. It also covers the
**text towers of natively multimodal 2026 models**, the usual VLA backbones: Qwen3.5 0.8B/2B/4B (base +
instruct), Gemma 4 E2B/E4B, Ministral 3 3B/8B, Cosmos-Reason2-2B (GR00T N1.7's backbone),
LFM2.5-VL 450M/1.6B/3B and SmolVLM2. The backbone is fine-tuned with LoRA, fully, or kept frozen. The
full list, the selection rule and per-goal picks are in HaleBlocks `docs/llm_backbones.md`.

For a multimodal checkpoint only its decoder and LM head are loaded. Navik-VLA's own vision encoder
(`--vision_encoder`) and projector feed it, so the checkpoint's multimodal pre-training is kept
without its vision tower. Hybrid decoders are supported: Qwen3.5 linear attention, LFM2.5
convolutions and Gemma 4 sliding windows. For Gemma 4, `NavikVLM` passes each position's token id
(the image token for image slots) alongside the spliced embeddings, which Gemma's per-layer
embeddings need. Examples: `configs/examples/llm_qwen3_5_4b_base.yaml`,
`configs/examples/llm_gemma4_e4b.yaml`, `configs/examples/llm_cosmos_reason2_2b.yaml`.
Install with `uv sync --extra finetune`.

```bash
hale-wam-train --dataset droid --droid_data_root /data/droid_100 \
    --llm_backbone qwen2.5-1.5b --llm_finetune lora --llm_lora_r 16 --llm_lora_alpha 32

hale-wam-train --llm_backbone hale-autoregressive --llm_checkpoint ckpt/ar/last.pt
```

```mermaid
flowchart LR
  IMG["images"] --> VIT["ViT + image projector<br/>(emb_dim)"] --> UP["to_llm<br/>emb_dim → H"]
  ST["states"] --> SE["StateEncoder<br/>(emb_dim)"] --> UP
  TXT["token ids<br/>(LLM tokenizer + VLA special tokens)"] --> EMB["LLM embeddings (H)"]
  UP --> SEQ["spliced sequence (H)"]
  EMB --> SEQ
  SEQ --> LLM["pretrained LLM<br/>LoRA / full / frozen"]
  LLM --> LOG["LM head → language loss"]
  LLM --> DOWN["from_llm<br/>H → emb_dim"]
  DOWN --> ACT["flow-matching action decoder<br/>at &lt;halo_action&gt;"]
  DOWN --> DIT["DiT video predictor<br/>at &lt;halo_world_video&gt; / image slots"]
```

* **Bridge.** `models/language_decoder.py::PretrainedLanguageDecoder` projects image and state
  embeddings into the LLM width and the final hidden states back to `emb_dim`. The action and
  video heads are unchanged. The LLM supplies its own positions, so the built-in positional
  encoding is not used, and neither are `token_embedding`, `causal_decoder` or `lm_head`.
* **Tokens.** `<image>`, `<halo_action>`, `<state>` and `<halo_world_video>` are added to the
  LLM's tokenizer before fine-tuning is configured. Their ids and the vocabulary size are written
  into `NavikVLMConfig`, and `hale-wam-train` hands that tokenizer to the dataloader, so the
  dataset's ids match the model. The WebDataset fingerprint includes the backbone, so shards are
  rebuilt when the tokenizer changes.
* **Embeddings.** The new special tokens must be learned (`<halo_action>` / `<halo_world_video>`
  keep their embedding in the sequence), so token embeddings and the LM head train by default;
  `--llm_freeze_embeddings` turns that off.
* **Dtype.** The LLM loads in `--llm_dtype` (bfloat16 by default); the bridge and VLA heads stay
  in float32 and inputs / outputs are cast at the boundary.
* **Prompt format.** The datasets build ChatML-style prompts. SmolLM2 and Qwen use ChatML
  natively; other families tokenise those markers as plain text, which works but is not their
  native chat template.

| flag | default | meaning |
|---|---|---|
| `--llm_backbone` | none (built-in decoder) | registered backbone name |
| `--llm_model_id` | registered repo | another repo / local path of the same family |
| `--llm_checkpoint` | - | NavikDiffusionLLM `.pt` for `hale-*` |
| `--llm_finetune` | `lora` | `lora` / `full` / `frozen` |
| `--llm_lora_r`, `--llm_lora_alpha`, `--llm_lora_dropout` | 16, 32, 0.05 | LoRA hyper-parameters |
| `--llm_freeze_embeddings` | off | keep embeddings / LM head frozen |
| `--llm_dtype` | `bfloat16` | weight dtype |
| `--llm_gradient_checkpointing` | off | trade compute for activation memory |

## LFM3 (LiquidAI): the recommended default

`lfm3-1.7b` is the default choice when a pretrained backbone is wanted: 1.73B parameters, a hybrid
decoder (full attention + short convolutions + SwiGLU), and `auto_map` custom modelling code, so
the loader passes `trust_remote_code=True` automatically (`llm_trust_remote_code` overrides it).

| name | repo | parameters | notes |
|---|---|---|---|
| `slm4all-v1` | `slm4all/SLM4ALL-v1` | 135M | master pretraining/midtraining/post-training default (Apache-2.0, Llama/SmolLM2 arch) |
| `lfm3-1.7b` | `LiquidAI/LFM3-1.7B` | 1.73B | optional 1.73B hybrid decoder |
| `lfm3-1.7b-base` | `LiquidAI/LFM3-1.7B-Base` | 1.73B | optional 1.73B hybrid base decoder |
| `lfm3-omni-2b` | `LiquidAI/LFM3-Omni-2B` | 2B | `configs/n_omni/`, replaces encoder + projector too, see [`omni_backbone.md`](omni_backbone.md) |
| `qwen3.5-0.8b` | `Qwen/Qwen3.5-0.8B` | 0.75B | `configs/pico/` default (Apache-2.0, hybrid linear/full attention; text tower of a multimodal checkpoint) |
| `minicpm5-1b` | `openbmb/MiniCPM5-1B` | 1.08B | `configs/nano/` default (Apache-2.0, GQA Llama arch) |
| `minicpm5-2b` | `openbmb/MiniCPM5-2B` | 2.52B | long-context dense GQA LLM (Apache-2.0) |
| `ouro-1.4b` / `-thinking` | `ByteDance/Ouro-1.4B(-Thinking)` | 1.40B | `configs/base/` Looped LM (24 layers × 4 UT steps, Apache-2.0) |
| `ouro-2.6b` / `-thinking` | `ByteDance/Ouro-2.6B(-Thinking)` | 2.60B | larger Looped LM (24 layers × 4 UT steps, Apache-2.0) |
| `sa2va-1b` / `sa2va-4b` | `ByteDance/Sa2VA-1B` / `4B` | 1.16B / 3.94B | extracts `Qwen2ForCausalLM` text tower from `Sa2VAChatModel` (Apache-2.0) |

LoRA targets are the decoder's real layer names (`q_proj`, `k_proj`, `v_proj`, `o_proj`,
`in_proj`, `out_proj`, `w1`, `w2`, `w3`), from `models/llm_registry.py`.

Measured on CPU, 64 px images, `llm_finetune: frozen`, FastViT-T8 encoder:

```
build 93.1 s (1.73B weights) | vision tokens 4 | forward 0.6 s | trainable 0 / 1,728,801,536
```

That is a wiring check - the loop runs and shapes line up - not a quality result. Pairing the 1.7B
decoder with a 3.17M vision encoder keeps the vision side small; see
`configs/examples/llm_lfm3_1_7b.yaml`.

```bash
hale-wam-train --config configs/examples/llm_lfm3_1_7b.yaml
hale-wam-train --llm_backbone lfm3-1.7b --llm_finetune lora --llm_lora_r 16
```

## LoRA on a pretrained LLM: what trains, and what it costs

LoRA (low-rank adaptation) leaves every pretrained weight fixed and learns two small matrices
per adapted layer, `B @ A`, so the update has rank `r`. The backbone stays the size it was
downloaded; only the adapters, the new token rows and the VLA heads train.

`examples/llm_lora_demo.py` builds the same VLA four ways and prints the counts
(SmolLM2-135M, `--llm_lora_r 16 --llm_lora_alpha 32`):

```bash
PYTHONPATH=src python examples/llm_lora_demo.py            # ~270 MB download, CPU is fine
PYTHONPATH=src python examples/llm_lora_demo.py --backbone qwen3-0.6b --r 8
```

```
1. smollm2-135m: smollm2, 0.14B language parameters, text, attention full
   LoRA targets (7): q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
2. what trains, for the same VLA
  LLM frozen                           57.27M of   191.8M (29.9%), LLM   0.00M of  134.5M
  LoRA + embeddings (default)          90.46M of   196.7M (46.0%), LLM  33.20M of  139.4M
  LoRA, embeddings frozen              62.15M of   196.7M (31.6%), LLM   4.88M of  139.4M
3. one forward pass with the LoRA model (synthetic batch)
  logits (1, 400, 49156) (vocab 49156), action hidden (1, 1, 512), world-video hidden (1, 1, 512)
  LLM weights are torch.bfloat16; the bridge and the action / video heads stay float32
```

Read the three rows as the cost of each choice:

* **frozen** trains no language weight (`0.00M of 134.5M`); the 57.27M are the VLA's own
  encoder, projector, action decoder and video predictor.
* **LoRA + embeddings** (the default) trains 33.20M language parameters: 4.88M adapters and the
  resized token-embedding matrix (28.32M, tied to the LM head in SmolLM2). Those rows are new
  parameters and must train, or the model cannot emit `<halo_action>` / `<halo_world_video>`.
* **LoRA, embeddings frozen** keeps exactly the adapters: 4.88M language parameters, 3.5% of the
  LLM. Use it when the tokenizer already has the special tokens, or when the LM head is shared.

Adapters scale with rank, not with the model: `--llm_lora_r 8` halves the adapter count of
`r=16`, `--llm_lora_alpha` sets the scale (the update is multiplied by `alpha / r`). Targets come
from the backbone's family (Llama-style decoders adapt q/k/v/o and the three MLP projections,
Phi adapts its fused projections), so LoRA lands on the layers that model actually has; the
demo prints them.

A 4B backbone loads at about 8 GB in bfloat16. With LoRA the adapters add little, so the rest of
the memory budget is activations and the optimiser state for the few trainable tensors; measure a
step on your GPU with `--llm_gradient_checkpointing` on and off. Gradient checkpointing recomputes
activations in the backward pass, which costs compute per step in exchange for a much smaller
activation footprint. The full fine-tune (`--llm_finetune full`) trains every language weight, so
the optimiser state alone is about `12 x` the bfloat16 weights; use it only for a small backbone.

### Add a backbone that is not in the registry

The registry is `hale_core.nn.llm.registry` (in HaleBlocks). An entry is an `LLMBackboneSpec`:
name, family, `source` (`hf` or `hale`), `model_id`, size, modality and its LoRA target list:

```python
from hale_core.nn.llm import register_llm_backbone
from hale_core.nn.llm.spec import LLMBackboneSpec

register_llm_backbone(
    LLMBackboneSpec(
        name="my-llm-1b", family="llama", source="hf", model_id="org/my-llm-1b",
        params_b=1.0, modality="text", attention="full",
        lora_targets=("q_proj", "k_proj", "v_proj", "o_proj"),
    )
)
```

`--llm_backbone my-llm-1b` then works, with `lora` / `full` / `frozen` as for any other entry.
Register it before the config is built (an import in the launch script is enough). A family the
loader does not know falls back to a plain `AutoModelForCausalLM`, which is correct for a normal
decoder-only model.
