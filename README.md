# HALE-WAM

An open, MIT-licensed PyTorch Vision-Language-Action and World-Action Model uniting language reasoning, flow-matching control, and MeanFlow RGB+Depth world modeling across multi-embodiment robotics.

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-hale--wam--checkpoints-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/naveenkumarbasaanitha/hale-wam-checkpoints)
[![Project Page](https://img.shields.io/badge/Project%20Page-live-C8102E)](https://basaanithanaveenkumar.github.io/HALE-WAM/)
[![Technical Report](https://img.shields.io/badge/Technical%20Report-HTML-444)](https://basaanithanaveenkumar.github.io/HALE-WAM/report/)

![HALE-WAM World-Action VLA & MeanFlow DiT Architecture](assets/hale_wam_world_model_architecture.png)

## Overview

HALE-WAM (`Halo_VLA`) is a modular, registry-driven world-action framework that teaches a single LoRA-adapted Vision-Language Model to reason, imagine future RGB+depth scenes, and execute continuous robot control from one causal token stream.

- **Unified World-Action Stream:** Interleaves multi-camera RGB frames, proprioceptive state, instructions, 24 `<halo_world_video>` tokens, and 4 `<halo_action>` query tokens in a single causal sequence decoded simultaneously by language, flow-matching action, and MeanFlow DiT world-model heads.
- **Sample-Efficient 3-D & Cross-Attended Control:** Supports optional TPVFormer 3-D tri-plane lifting (`xy`/`xz`/`yz`), 4 cross-attended action queries outputting a unified 16-step 70-DoF chunk across embodiments (`bimanual_panda`, `aloha`, `g1`, `droid`), DINOv2 REPA alignment, and late SE(3) `DepthActionConsistency`.
- **Single-Cache LoRA + Muon Pipeline & Bimanual RL:** Uses a unified WebDataset cache (`TeacherTargetAnnotator` embeds frozen DINOv2 and DA3 targets once for 0 MB teacher VRAM during training), LoRA-only adaptation with the Muon optimizer, and direct PPO/GRPO post-training (`bc_warm_start: false`) in MuJoCo with pluggable VLM reward judges.

> **Status:** Under active development. Pretraining, midtraining, and RL post-training recipes are runnable end-to-end; checkpoints, resolved configs, and rollout GIFs are published via the stage-gated publisher to [Hugging Face (`naveenkumarbasaanitha/hale-wam-checkpoints`)](https://huggingface.co/naveenkumarbasaanitha/hale-wam-checkpoints).

## Architecture

```text
          Multi-Camera RGB + Proprioception + Instruction
                                 │
                                 ▼
      ┌──────────────────────────────────────────────────────────┐
      │  Vision Encoder + Projector / TPVFormer 3-D Lifting      │
      │  from_llm / FastViT / PE-Spatial  ·  xy / xz / yz planes │
      └──────────────────────────────────────────────────────────┘
                                 │
                                 ▼
      ┌──────────────────────────────────────────────────────────┐
      │  Unified Causal Stream                                   │
      │  <image>  <state>  text  <halo_world_video>×24  <act>×4  │
      └──────────────────────────────────────────────────────────┘
                                 │
                                 ▼
      ┌──────────────────────────────────────────────────────────┐
      │  LoRA VLM Backbone (bf16, LoRA-only)                     │
      │  Qwen3.5-0.8B / VisionPsy2-490M / SmolVLM2-256M          │
      │  (optional Nimbus MoE loop, MoT, or Dual-System VLA)     │
      └────┬───────────────────────┬───────────────────────┬─────┘
           │                       │                       │
           ▼                       ▼                       ▼
┌─────────────────────┐ ┌─────────────────────┐ ┌─────────────────────┐
│ Language & <act_*>  │ │  FlowActionDecoder  │ │    MeanFlow DiT     │
│ Token Head          │ │  4 cross-attn q's   │ │ RGB + Metric Depth  │
│ Text + RT-2 bins    │ │  16-step 70-DoF     │ │ + DINOv2 REPA       │
└─────────────────────┘ │  ODE / SDE chunk    │ │ 4-step sampling     │
                        └──────────┬──────────┘ └──────────┬──────────┘
                                   │                       │
                                   └───────────┬───────────┘
                                               ▼
                               Late SE(3) DepthActionConsistency
```

## Features

- **Model Variants:**
  - Nimbus (`VisionPsy2-490M`, `Qwen3.5-0.8B`, `SmolVLM2-256M`) with optional looped MoE transformer (`nimbus_transformer`)
  - TPVFormer 3-D tri-planes (`configs/nimbus_tpv/base.yaml`) vs plain 2-D MLP projectors
  - Mixture of Transformers (`configs/examples/mot.yaml`) with routed and shared experts
  - Dual-System VLA (`configs/dual_system/basic.yaml`) separating System 2 VLM planning from System 1 flow control, plus VITA-WAM flow matching
- **World-Model & Action Conditioning:**
  - 4 cross-attended `<halo_action>` query tokens emitting a single 16-step unified 70-DoF `EmbodimentSlots` action chunk (`bimanual_panda`, `aloha`, `g1`, `droid`)
  - 24 `<halo_world_video>` tokens (`6` frames × `4` tokens/frame) driving MeanFlow 4-step RGB+depth sampling
  - Pluggable DiT decoders (`patch_linear`, `conv_decoder` with DySample upsampling, `dino_latent_decoder`)
  - DINOv2 REPA representation alignment, 6-DoF ego-motion prediction, and late SE(3) `DepthActionConsistency`
- **Simulation & RL Post-Training:**
  - Native 16-DoF `BimanualPanda` (dual Franka Emika Panda) and 5 RoboEval task families (`lift_pot`, `lift_tray`, `pack_box`, `cube_handover`, `rotate_valve`) via `ext_pkgs/RoboEval` (Apache-2.0) and `ext_pkgs/mujoco_menagerie`
  - ALOHA simulation tasks (`hurdle_transfer`, multi-task BC)
  - Direct PPO and GRPO (`bc_warm_start: false`) with pluggable VLM reward judges (Google Gemini `gemini-2.5-flash`, Qwen-VL, SmolVLM2)
- **Training Infrastructure:**
  - Unified WebDataset single cache (`data/webdataset/` shards + manifests) with `TeacherTargetAnnotator` computing frozen DINOv2 and DA3 targets once for 0 MB teacher VRAM during training
  - LoRA-only VLM adaptation paired with the Muon optimizer (`match_rms_adamw`), EMA weights, and temporal curriculum
  - Stage-gated Hugging Face Hub auto-publisher (`hale-wam-publish`)
  - Default epoch and RL rollout GIF/MP4 visualizations (`quadrant.gif`, `rollout_model_view.gif`, `rollout_task.gif`)
  - `loguru` persistence to `<ckpt_dir>/train.log`, TensorBoard logging, GPU gap monitoring, and config-driven `METRICS` registry

## Installation

Requires Python `>=3.12` and PyTorch `>=2.0.0`. Use `uv` so git dependencies (`hale-blocks`, `halos-lift`, `geocalib`) resolve cleanly from `pyproject.toml`:

```bash
git clone --recurse-submodules https://github.com/basaanithanaveenkumar/HALE-WAM.git
cd HALE-WAM
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .
```

Install optional extras as needed and link CLI scripts into `.venv/bin`:

```bash
uv pip install -e ".[rl,webdataset,finetune,dev]"
make install-scripts
```

## Quick Start

### Training

Stages 1–3 follow the `Makefile` pipeline (`pretrain` → `midtrain` → `posttrain`/`posttrain-grpo`), using Apache-2.0 and native MuJoCo simulation data:

```bash
# Stage 1 — Pretrain on egocentric human actions (arete-robotics/egocentric-10k-actions-sample, Apache-2.0)
hale-wam-train --config configs/nimbus/pretrain_mix.yaml

# Stage 2 — Midtrain on MuJoCo ALOHA multi-task BC with RGB + Depth + DINO + DepthActionConsistency
hale-wam-train --config configs/nimbus/midtrain.yaml \
  --init_from outputs/experiments/nimbus_pretrain_mix/halo_vla_best.pt

# Or run the default Makefile recipe targets sequentially
make pretrain
make midtrain PRETRAIN_CKPT=outputs/experiments/nimbus_pretrain/halo_vla_best.pt

# Stage 3 / 4 — Direct RL post-training (bc_warm_start: false)
hale-wam-vlm-ppo all --config configs/roboeval/ppo.yaml
make posttrain          # ALOHA VLM-PPO (configs/nimbus/ppo.yaml)
make vlm-ppo-small      # Fast 80-step VLM-PPO (configs/rl/vlm_ppo_small.yaml)
make vlm-grpo-small     # Fast 80-step VLM-GRPO (configs/rl/vlm_grpo_small.yaml)
```

### CLI Tools, Profiling & Hub

```bash
# Inspect resolved YAML configuration
make trace CONFIG=configs/nimbus/midtrain.yaml

# Inference-only latency & FLOPs profiling (excludes training-only world-model heads)
hale-wam-profile --config configs/nimbus/pretrain_mix.yaml --inference-only

# Render architecture walkthrough animations, run inference, or dream from text
hale-wam-showcase --config configs/nimbus/midtrain.yaml --webp
hale-wam-infer --checkpoint outputs/experiments/nimbus_midtrain/halo_vla_best.pt
hale-wam-dream --checkpoint checkpoints/halo_vla_epoch5.pt --text "One day, a little girl found a needle."

# Publish stage checkpoints, configs, and GIFs to Hugging Face Hub
hale-wam-publish checkpoints --repo-id naveenkumarbasaanitha/hale-wam-checkpoints

# Monitor training logs & rollout visualizations
uv run --no-sync tensorboard --logdir outputs/experiments/nimbus_midtrain/tb
```

### Loading a Model in Python

```python
import torch
from Halo_VLA.core.config import HaloVLMConfig
from Halo_VLA.nn.models.halo_vla import HaloVLM

cfg = HaloVLMConfig(world_model_targets=("rgb", "depth"))
model = HaloVLM(cfg).eval()
ids = torch.tensor([[
    cfg.image_token_id, cfg.image_token_id, 1, 2,
    cfg.state_token_id, 3, cfg.action_token_id, cfg.world_video_token_id,
]])
with torch.no_grad():
    logits, action_h, vis_ctx, wv_h = model(
        torch.randn(1, 2, 3, 224, 224),
        ids,
        torch.ones_like(ids),
        torch.randn(1, 1, 32),
    )
    actions = model.sample_actions(action_h)
    frames = model.predict_visual_future(
        torch.rand(1, 2, 3, 224, 224),
        vis_ctx,
        num_frames=2,
        world_video_query_hiddens=wv_h,
        num_ode_steps=4,
    )["rgb"]
```

## Project Structure

```text
HALE-WAM/
├── configs/             Standalone YAML configs (nimbus, roboeval, rl, dual_system, examples, smoke)
├── src/Halo_VLA/
│   ├── core/            12 registries, builder, Pydantic config schemas, prompts, exceptions
│   ├── nn/              layers/, blocks/, and models/ (HaloVLM, DiT, MoT, VITA)
│   ├── losses/          objectives/, regularizers/, and composite visual/geometry losses
│   ├── metrics/         quality/, diagnostics/, and performance/ metrics
│   ├── data/            datasets, WebDataset single cache, action tokens
│   ├── training/        Stage 1–3 trainer, TeacherTargetAnnotator, Muon/aux optimizers, schedules, checkpoints
│   ├── evaluation/      inference, rollouts, benchmarks, smoke summary
│   ├── visualization/   GIF/MP4 renderers, showcase, TensorBoard views
│   ├── logging_utils/   loguru + TensorBoard setup and GPU gap monitoring
│   ├── cli/             21 thin hale-wam-* entry points
│   ├── dual_system/     System 2 / System 1 VLA package
│   ├── simulation/      MuJoCo environments, BimanualPanda/ALOHA tasks, Menagerie assets
│   ├── rl/              PPO/GRPO trainers, rollout buffers, policies, VLM reward judges
│   └── hub/             Hugging Face dataset and stage-gated checkpoint publishers
├── tests/               Mirrored unit and integration tests
├── docs/                Guides for architecture, lifting, world model, VLM PPO, and Hub
├── project-page/        GitHub Pages site and engineering blog (project-page/blog/)
├── technical_report/    arXiv LaTeX preprint (main.tex) and submission bundle
├── ext_pkgs/            Submodules (RoboEval, mujoco_menagerie, Hale-NeuralLens, DA3, MoGe, etc.)
└── scripts/             Helper and smoke-run scripts
```

## Configuration

### Model & Stage Configurations

| Config | Suite | Backbone | Tokens (`wv`/frame · `act`) | Stage / Dataset | Key Settings |
|---|---|---|---|---|---|
| [`configs/nimbus/base.yaml`](configs/nimbus/base.yaml) | Nimbus | `visionpsy2-490m` (LoRA `r=32`) | default · default | `hf_stream` (`aloha`) | `action_dim=14`, `meanflow_dit` (`rgb`, 4 steps) |
| [`configs/nimbus/pretrain_mix.yaml`](configs/nimbus/pretrain_mix.yaml) | Nimbus | `qwen3.5-0.8b` (LoRA `r=32`) | `4` · `4` | `pretrain_mix` (`arete-robotics/egocentric-10k-actions-sample`) | `action_dim=70`, `muon`, `conv_decoder` + `dysample`, `rgb+depth+dino` |
| [`configs/nimbus/midtrain.yaml`](configs/nimbus/midtrain.yaml) | Nimbus | `qwen3.5-0.8b` (LoRA `r=32`) | `4` · `4` | `simulation_bc` (ALOHA 3-cam, `multi_task`) | `action_dim=70`, `muon`, `ego_motion`, `depth_action` (`0.005`), 4-step DiT |
| [`configs/nimbus/ppo.yaml`](configs/nimbus/ppo.yaml) | Nimbus RL | `midtrain` trunk (`llm_lora_r=81`) | `4` · `4` | ALOHA `hurdle_transfer` | `ppo`, `bc_warm_start: false`, `sim_height` (`smolvlm2_256m`), 40 iters |
| [`configs/nimbus_qwen35_0_8B/pretrain_mix.yaml`](configs/nimbus_qwen35_0_8B/pretrain_mix.yaml) | Qwen3.5 | `qwen3.5-0.8b` (LoRA `r=32`) | default · default | `pretrain_mix` (`arete-robotics/egocentric-10k-actions-sample`) | `action_dim=70`, `muon`, `rgb+depth+dino` |
| [`configs/nimbus_qwen35_0_8B/midtrain.yaml`](configs/nimbus_qwen35_0_8B/midtrain.yaml) | Qwen3.5 | `qwen3.5-0.8b` (LoRA `r=32`) | default · default | `simulation_bc` (`sim_num_tasks=100`) | `action_dim=70`, `muon`, `depth_action` consistency |
| [`configs/nimbus_smolvlm2_256M/base.yaml`](configs/nimbus_smolvlm2_256M/base.yaml) | SmolVLM2 | `smolvlm2-256m` (LoRA `r=32`) | default · default | Base config | `action_dim=14`, `meanflow_dit` (`rgb`) |
| [`configs/nimbus_tpv/base.yaml`](configs/nimbus_tpv/base.yaml) | TPVFormer | `slm4all-v1` (LoRA `r=32`) | default · default | Base config | `pe_spatial_large`, `tpvformer` `[12, 12, 4]` tri-planes |
| [`configs/roboeval/ppo.yaml`](configs/roboeval/ppo.yaml) | RoboEval | `midtrain` trunk | `4` · `4` | `BimanualPanda` `lift_pot` (16-DoF) | `ppo`, `bc_warm_start: false`, `vlm_rating` (`smolvlm2_256m`), 40 iters |
| [`configs/rl/vlm_ppo_small.yaml`](configs/rl/vlm_ppo_small.yaml) | RL | `default` trunk | default · default | ALOHA 80-step lift | `ppo`, `bc_warm_start: false`, 6 iters |
| [`configs/rl/vlm_grpo_small.yaml`](configs/rl/vlm_grpo_small.yaml) | RL | `default` trunk | default · default | ALOHA 80-step lift | `grpo`, `bc_warm_start: false`, 4 iters |
| [`configs/dual_system/basic.yaml`](configs/dual_system/basic.yaml) | Dual-System | `slm4all-v1` (LoRA `r=16`) | default · default | Base config | `halo_vit`, `dual_system: basic`, `action_dim=32` |
| [`configs/examples/mot.yaml`](configs/examples/mot.yaml) | MoT | `halo_mot` (8L, 16H, 6+2 experts) | default · default | Example config | `halo_vit`, top-2 MoE routing, `halo_flow` |
| [`configs/smoke/overfit.yaml`](configs/smoke/overfit.yaml) | Smoke | 2-layer `halo_decoder` | default · default | 16-sample CPU smoke | 112 px `halo_vit`, `world_model: none` |

### Key Hyperparameters

- **Adaptation & Optimizer:** LoRA-only (`lora_r: 32`, `lora_alpha: 64`, `lora_target: all` in Nimbus training configs; `llm_lora_r: 81` in `configs/nimbus/ppo.yaml`); Muon (`momentum: 0.98`, `ns_steps: 5`, `adjust_lr_fn: match_rms_adamw`), `ema_decay: 0.999`, `precision: bf16`.
- **Action & World Tokens:** `action_dim: 70`, `chunk_size: 16`, `num_action_query_tokens: 4`, `prediction_horizon_seconds: 3.0`, `world_model_fps: 2.0` (`6` frames × `4` tokens/frame = `24` `<halo_world_video>` tokens).
- **MeanFlow DiT:** `hidden_size: 1024`, `depth: 6`, `num_heads: 16`, `patch_size: 8`, `decoder_type: conv_decoder`, `upsampler: dysample`, `num_sample_steps: 4` (midtrain) / `8` (pretrain).
- **Late SE(3) Consistency:** `consistency.choice: depth_action`, `weight: 0.005`, `warmup_steps: 4000`, `ramp_steps: 1000`, `detach_depth: true`.
- **Commercial-Use Datasets:** `arete-robotics/egocentric-10k-actions-sample`, `RoboCOIN/*`, `cadene/droid_1.0.1`, and `HuggingFaceVLA/libero` (all Apache-2.0), plus native MuJoCo `simulation_bc`.

## Testing

```bash
.venv/bin/ruff check --ignore N999,N812,N806 src/Halo_VLA tests/ai_generated
.venv/bin/mypy src
MUJOCO_GL=egl .venv/bin/pytest -q
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q
```

## References & Related Work

- **Project Page:** [basaanithanaveenkumar.github.io/HALE-WAM](https://basaanithanaveenkumar.github.io/HALE-WAM/)
- **Engineering Blog:** [basaanithanaveenkumar.github.io/HALE-WAM/blog](https://basaanithanaveenkumar.github.io/HALE-WAM/blog/) (source: `project-page/blog/`)
- **Technical Report:** [HTML Report](https://basaanithanaveenkumar.github.io/HALE-WAM/report/) · [arXiv LaTeX (`technical_report/main.tex`)](technical_report/main.tex) · [arXiv Upload Bundle](technical_report/arxiv_submission.tar.gz)
- **Visual Walkthrough:** [Architecture Showcase (`assets/hale_wam_showcase.webp`)](assets/hale_wam_showcase.webp)
- **Submodules (`ext_pkgs/`):** [Hale-NeuralLens](ext_pkgs/Hale-NeuralLens), [RoboEval](ext_pkgs/RoboEval), [MuJoCo Menagerie](ext_pkgs/mujoco_menagerie), [Depth-Anything-3](ext_pkgs/Depth-Anything-3), [MoGe](ext_pkgs/MoGe), [GeoCalib](ext_pkgs/GeoCalib), [RoboCasa](ext_pkgs/robocasa)
- **Core Documentation:** [Architecture](docs/architecture.md) · [Configuration](docs/configuration.md) · [World Model](docs/world_model.md) · [Spatial Lifting](docs/lifting.md) · [Mixture of Transformers](docs/mixture_of_transformers.md) · [Dual System](docs/dual_system.md) · [VLM-Reward PPO](docs/vlm_ppo.md) · [Distributed & WebDataset](docs/distributed.md) · [Experiments](docs/experiments.md) · [HF Datasets](docs/hf_dataset.md)
- **Foundational Methods:** MeanFlow (Geng et al.) · TPVFormer (Huang et al.)

## License

MIT License — see [LICENSE](LICENSE). Third-party submodules in [`ext_pkgs/`](ext_pkgs/) and external datasets retain their respective permissive licenses (MIT, Apache-2.0, BSD, CC0).
