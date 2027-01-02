# Configuration

A run is configured in two layers:

* **YAML run configs** (`configs/*.yaml`, schema `src/Navik_VLA/config/run_config.py::VLARunConfig`). Each
  standalone YAML uses explicit single-choice `choice:` blocks (`model.vision`, `model.projector`,
  `model.lifter`, `model.llm`, `model.action`, `model.world_model`, `model.consistency`,
  `model.dual_system`) without `inherits:`. `hale-wam-train --config <yaml>` reads one, and
  command-line flags override it.
* **`NavikVLMConfig`** (`src/Navik_VLA/config/model_config.py`), the model dataclass every run builds. YAML keys
  without a CLI flag (architecture sizes) are set on it directly, as is `--model_option KEY=VALUE`.

## YAML run configs

```bash
hale-wam-train --config configs/base.yaml                      # every default, spelled out
hale-wam-train --config configs/smoke/overfit.yaml                   # CPU smoke test
hale-wam-train --config configs/dual_system/openhelix.yaml --dual_system_option async_steps=60
hale-wam-train --config configs/examples/llm_qwen3_5_4b_base.yaml --epochs 20
```

```yaml
variant: my_run
device: cuda
model:
  latent_dim: 512                 # shared VLA latent width (maps to NavikVLMConfig.emb_dim)
  vision:   {choice: siglip, image_size: 224}
  projector: {choice: qformer, qformer: {num_queries: 32}}
  lifter:   {choice: none}
  llm:      {choice: gemma4-e4b, use_lora: true, lora_r: 16, attn_implementation: eager}
  action:   {choice: navik_flow, action_dim: 7, state_dim: 8, chunk_size: 16}
  world_model: {choice: meanflow_dit, targets: [rgb], num_predict_frames: 5}
  consistency: {choice: none}
  dual_system: {choice: openhelix, async_steps: 10}
train:  {epochs: 20, batch_size: 8, lr: 1.0e-4, checkpoint: {dir: checkpoints/run1}}
data:   {dataset: droid, droid: {data_root: /data/droid_100}, webdataset: {enabled: false}}
eval:   {val_fraction: 0.05}
logging: {tensorboard_dir: runs}
viz:    {every_n_steps: 100}
```

| section | contents | reaches |
|---|---|---|
| `model` | `latent_dim` (`emb_dim`) plus single-choice slots: `vision` (`navik_vit` / pretrained / `none`), `projector` (`mlp` / `qformer` / `gated_cross_attention` / `none`), `lifter`, `llm` (`navik_decoder` / `navik_mot` / HF / Omni), `action` (`navik_flow` / `rt2_tokens` / `both`), `world_model` (`meanflow_dit` / `none`), `consistency` (`depth_action` / `none`), `dual_system` | CLI flags + `NavikVLMConfig` |
| `train` | epochs, batch size, optimiser, `resume`, `checkpoint`, `nproc` | CLI flags |
| `data` | `dataset` (`eo` / `moma` / `droid`), `droid` (also `normalize`, `frame_cache_dir`, `all_moments`: [behaviour cloning](behaviour_cloning.md)), `moma`, `webdataset` | CLI flags |
| `eval`, `logging`, `viz` | validation split, TensorBoard, training GIFs | CLI flags |

Rules:

* **Single choice & strict validation.** Every slot under `model` picks one `choice`. Unknown keys, unknown backbones, inactive sibling blocks (e.g. `navik_decoder` alongside `lfm3-1.7b-base`, or `navik_vit` alongside `fastvit_t8`), `depth_action` consistency without `depth` in `world_model.targets`, and invalid dual-system combinations fail immediately with `NavikVLAConfigError`.
* **Precedence.** Only active keys set in the YAML are forwarded; command-line flags override the YAML.
* **`model.llm`.** Pick `navik_decoder` (from-scratch causal transformer + optional MoE), `navik_mot` (Mixture of Transformers), or any registered pretrained LLM / Omni (`lfm3-1.7b-base`, `lfm3-1.7b`, `lfm3-omni-2b`, `qwen3.5-4b-base`, etc.).
* **`model.dual_system`.** `choice` (`none`, `basic`, `lcb`, `dp_vla`, `hirt`, `robodual`, `dexvla`, `openhelix`, `custom`) plus preset overrides. `--dual_system_option` flags merge on top. See `docs/dual_system.md`.
* **Standalone configs.** Every YAML under `configs/` is self-contained (no `inherits:`). The resolved YAML plus CLI flags is saved as `<ckpt_dir>/run_config.yaml`.

Shipped configs:

| file | what |
|---|---|
| `configs/base.yaml` | every field with its default |
| `configs/smoke/overfit.yaml` | small model, 16 samples, no DiT: smoke test |
| `configs/smoke/overfit_world_model.yaml` | the same with a small DiT: smoke test of the world model |
| `configs/examples/navik_vla_qformer.yaml`, `navik_vla_gated_xattn.yaml` | Q-Former / gated cross-attention projectors |
| `configs/examples/navik_vla_flow_matching.yaml` | larger flow head, longer schedule, validation |
| `configs/dual_system/{basic,lcb,dp_vla,hirt,robodual,dexvla,openhelix,custom_middle_layer}.yaml` | dual-system presets |
| `configs/examples/llm_qwen3_5_4b_base.yaml`, `llm_gemma4_e4b.yaml`, `llm_cosmos_reason2_2b.yaml` | 2026 LLM backbones (multimodal text towers) |
| `configs/examples/webdataset.yaml` | DDP training from WebDataset shards |

Needs HaleBlocks: `uv sync --extra config`.

## `NavikVLMConfig`

### Backbone

| Field | Default | Meaning |
|---|---|---|
| `vocab_size` | 49156 | cosmo2 tokenizer (49,152) + 4 special tokens |
| `image_token_id` / `action_token_id` / `state_token_id` / `world_video_token_id` | 49152 / 49153 / 49154 / 49155 | `<image>`, `<halo_action>`, `<state>`, `<halo_world_video>` |
| `emb_dim` | 512 | model width |
| `img_size`, `patch_size` | 224, 16 | 196 patches per frame |
| `vit_num_layers`, `vit_num_heads` | 6, 16 | dense ViT |
| `dec_num_layers`, `dec_num_heads` | 8, 16 | causal decoder |
| `use_moe`, `moe_num_routed_experts`, `moe_top_k`, `moe_num_shared_experts`, `moe_hid_scale` | True, 6, 2, 2, 1.2 | DeepSeekMoE FFN |
| `pos_encoding`, `rope_theta` | `rope`, 10000 | decoder positions: rotary, or `learned` (checkpoints from before RoPE) |
| `max_position_embeddings` | 2000 | table size for `pos_encoding: learned` |
| `gradient_checkpointing` | True | recompute decoder activations |

### Action (flow matching)

| Field | Default | Meaning |
|---|---|---|
| `action_dim` | 7 | per-step action size (the training CLI defaults to 32) |
| `action_chunk_size` | 16 | steps per `<halo_action>` token |
| `flow_hidden_dim` | 1024 | velocity MLP width |
| `flow_time_embed_dim` | 128 | sinusoidal time embedding |
| `flow_num_ode_steps` | 24 | Euler steps at inference |
| `flow_prediction` | `data` | the head outputs the clean chunk; `velocity` is what older checkpoints used |
| `state_dim`, `state_hidden_dims` | 32, (256, 512) | state encoder |

### World model (DiT)

| Field | Default | Meaning |
|---|---|---|
| `enable_visual_dit` | True | build the DiT head |
| `num_visual_predict_frames` | 5 | future frames (one world-action token each) |
| `dit_patch_size` | 8 | 784 tokens at 224 px |
| `dit_hidden_size`, `dit_depth`, `dit_num_heads`, `dit_mlp_ratio` | 512, 8, 8, 4.0 | DiT size |
| `dit_time_freq_dim` | 512 | timestep frequency embedding |
| `dit_max_resolution` | 224 | pixel resolution |
| `dit_num_sample_steps` | 4 | MeanFlow steps per predicted frame |
| `meanflow_ratio`, `meanflow_time_mean`, `meanflow_time_std` | 0.25, 0.0, 1.6 | share of interval samples; logit-normal times |
| `meanflow_adaptive_power`, `meanflow_adaptive_eps` | 0.5, 1e-3 | adaptive loss weight (0 = plain MSE); follow `loss_rgb_flow_mse` for progress |
| `visual_loss_weight` | 8.0 | λ_v in the total loss |

## Training flags (`hale-wam-train`)

| Flag | Default | Meaning |
|---|---|---|
| `--dataset` | `eo` | `eo` or `moma` |
| `--subset` | `interleave-temporal` | EO-Data1.5M subset |
| `--moma_data_root`, `--moma_camera` | -, `head` | MoMa clone and camera |
| `--moma_num_frames`, `--num_predict_frames`, `--moma_frame_stride` | 5, 5, 25 | context / future frames, stride |
| `--batch_size`, `--grad_accum_steps` | 1, 1 | effective batch = product |
| `--max_seq_len`, `--max_samples` | 256, 2000 | |
| `--action_dim`, `--state_dim`, `--action_chunk_size` | 32, 32, 16 | |
| `--epochs`, `--lr`, `--weight_decay`, `--grad_clip` | 5, 1e-4, 0.01, 1.0 | AdamW |
| `--action_loss_weight`, `--visual_loss_weight` | 1.0, config | loss weights |
| `--perceptual_weight`, `--ssim_weight`, `--temporal_weight` | 0.1, 0.4, 0 | anti-blur losses (0 = off) |
| `--resume` | - | checkpoint path |
| `--save_every`, `--keep_ckpts`, `--ckpt_dir` | 100, 3, `checkpoints` | `--save_every` counts optimizer steps |
| `--tensorboard_dir`, `--vis_every` | `runs`, 10 | logging |
| `--config` | - | YAML run config (above); flags override it |
| `--model_option KEY=VALUE` | - | set any `NavikVLMConfig` field (repeatable) |
| `--vision_encoder`, `--projector_type`, `--num_query_tokens` | `vit`, `mlp`, - | vision tower / projector |
| `--llm_backbone`, `--llm_finetune`, `--llm_lora_r`, `--llm_attn_implementation` | -, `lora`, 16, `sdpa` | pretrained LLM decoder (`docs/llm_backbone.md`) |
| `--dual_system`, `--dual_system_option KEY=VALUE` | `none` | dual-system VLA (`docs/dual_system.md`) |
| `--val_fraction`, `--eval_every` | 0, 1 | validation |
| `--nproc` | 0 | DDP processes: 0 = every visible CUDA GPU |
| `--webdataset*` | off | WebDataset shards (`docs/distributed.md`) |
