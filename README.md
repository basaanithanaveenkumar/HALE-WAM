<div align="center">

# HALE-WAM

**One causal stream to reason, imagine the future, and act.**

An open, MIT-licensed PyTorch **World-Action Model** uniting LoRA-adapted VLM reasoning, 4-step MeanFlow RGB+Depth imagination, and continuous flow-matching robot control across multi-embodiment robotics.

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-hale--wam--checkpoints-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/naveenkumarbasaanitha/hale-wam-checkpoints)
[![Project Page](https://img.shields.io/badge/Project%20Page-live-C8102E)](https://basaanithanaveenkumar.github.io/HALE-WAM/)
[![Technical Report](https://img.shields.io/badge/Technical%20Report-HTML-444)](https://basaanithanaveenkumar.github.io/HALE-WAM/report/)

<br/>

<img src="https://basaanithanaveenkumar.github.io/HALE-WAM/assets/hale_wam_architecture.png" alt="HALE-WAM Architecture" width="100%" />

</div>

## Overview

HALE-WAM (`Navik_VLA`) is a modular, config-driven robotics framework built around a single idea: **don't bolt a world model onto a policy — train them together in one causal token stream.**

- **Unified World-Action Stream** — Interleaves multi-camera RGB frames, proprioception, text instructions, `<halo_world_video>` queries, and 4 `<halo_action>` queries in a single sequence decoded by language, action, and MeanFlow DiT heads.
- **3-D Geometry & Cross-Attended Control** — Optional TPVFormer 3-D tri-plane lifting (`xy`/`xz`/`yz`), a unified 16-step 70-DoF action chunk across embodiments (`bimanual_panda`, `aloha`, `g1`, `droid`), DINOv2 REPA alignment, and late SE(3) `DepthActionConsistency`.
- **Single-Cache LoRA + Muon & Direct RL** — A unified WebDataset cache (`TeacherTargetAnnotator` embeds frozen DINOv2/DA3 targets once → **0 MB teacher VRAM** during training), LoRA-only adaptation with Muon, and direct PPO/GRPO (`bc_warm_start: false`) in MuJoCo with VLM reward judges.

> **Status:** Active development. Section 9 config-driven recipes, sequential model definitions, and layout guards are live on `main`; checkpoints and rollout GIFs publish to [Hugging Face](https://huggingface.co/naveenkumarbasaanitha/hale-wam-checkpoints).

## Architecture

```text
          Multi-Camera RGB + Proprioception + Instruction
                                │
                                ▼
     ┌─────────────────────────────────────────────────────────┐
     │  Vision Encoder + Projector / TPVFormer 3-D Lifting     │
     │  FastViT / ViT / PE-Spatial  ·  xy / xz / yz planes     │
     └─────────────────────────────────────────────────────────┘
                                │
                                ▼
     ┌─────────────────────────────────────────────────────────┐
     │  Unified Causal Token Stream                            │
     │  <image>  <state>  text  <halo_world_video>  <act>×4    │
     └─────────────────────────────────────────────────────────┘
                                │
                                ▼
     ┌─────────────────────────────────────────────────────────┐
     │  LoRA VLM Backbone (BF16, LoRA-only, Muon)              │
     │  Qwen3.5 / VisionPsy2 / SmolVLM2 / Ouro Looped MoE      │
     └────┬─────────────────────┬───────────────────────┬──────┘
          │                     │                       │
          ▼                     ▼                       ▼
┌───────────────────┐ ┌───────────────────┐ ┌───────────────────┐
│ Language & Action │ │ FlowActionDecoder │ │   MeanFlow DiT    │
│ Token Head        │ │ 4 cross-attn q's  │ │ RGB + Depth +     │
│ Text + RT-2 bins  │ │ 16-step 70-DoF    │ │ DINOv2 REPA       │
└───────────────────┘ │ ODE / SDE chunk   │ │ 4-step sampling   │
                      └─────────┬─────────┘ └─────────┬─────────┘
                                │                     │
                                └──────────┬──────────┘
                                           ▼
                            Late SE(3) DepthActionConsistency
```

## Features

| Area | Highlights |
|---|---|
| **Models** | `NavikVLM`, `VisTransformer`, `DiT`, `RGBFramePredictor`, `DecoderTransformer` (stacked & looped), and `OuroBackboneAdapter` with RoPE/ALiBi and input injection |
| **Action & World** | 4 cross-attended action queries → 16-step 70-DoF `EmbodimentSlots`; MeanFlow DiT (`patch_linear`, `conv_decoder` + DySample, `dino_latent_decoder`); SE(3) `DepthActionConsistency` |
| **Sim & RL** | 16-DoF `BimanualPanda` + 5 RoboEval tasks (`ext_pkgs/RoboEval`), ALOHA tasks, direct PPO/GRPO (`bc_warm_start: false`) with Gemini / Qwen-VL / SmolVLM2 judges |
| **Data & Caching** | Unified WebDataset single cache (`TeacherTargetAnnotator`), strict commercial-permissive allowlist (`configs/data/license_policy.yaml`) |
| **Config & Ops** | Section 9 node contracts & recipes, `loguru` persistence to `<ckpt_dir>/train.log`, config-driven `METRICS` registry, automatic GIF/MP4 rollout visualizations, `hale-wam-publish` |

## Installation

Requires Python `>=3.12` and PyTorch `>=2.0.0`. Use `uv` so git dependencies resolve cleanly from `pyproject.toml`:

```bash
git clone --recurse-submodules https://github.com/basaanithanaveenkumar/HALE-WAM.git
cd HALE-WAM
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[rl,webdataset,finetune,dev]"
make install-scripts
```

## Quick Start

### Run a Section 9 Recipe

Recipes under `configs/recipes/` are the single entry point combining pipeline, model, data, losses, metrics, training, evaluation, and visualization:

```bash
# Stacked DecoderTransformer prototype (CPU-friendly)
python -m Navik_VLA.cli.run --config configs/recipes/decoder_transformer_prototype.yaml

# Weight-shared looped Ouro prototype with normalized_add input injection
python -m Navik_VLA.cli.run --config configs/recipes/ouro_looped_prototype.yaml

# Variant recipe (base + dotted overrides)
python -m Navik_VLA.cli.run --config configs/recipes/decoder_transformer_variant.yaml

# Resume an interrupted stage or publish checkpoints to Hugging Face
python -m Navik_VLA.cli.run --config configs/recipes/decoder_transformer_prototype.yaml --resume <ckpt>
hale-wam-publish checkpoints --repo-id naveenkumarbasaanitha/hale-wam-checkpoints
```

### Load `NavikVLM` in Python

```python
import torch
from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.nn.models.navik_vla import NavikVLM

cfg = NavikVLMConfig(world_model_targets=("rgb", "depth"))
model = NavikVLM(cfg).eval()
ids = torch.tensor([[
    cfg.image_token_id, cfg.image_token_id, 1, 2,
    cfg.state_token_id, 3, cfg.action_token_id, cfg.world_video_token_id,
]])

with torch.no_grad():
    logits, action_h, vis_ctx, wv_h = model(
        torch.randn(1, 2, 3, 224, 224), ids, torch.ones_like(ids), torch.randn(1, 1, 32),
    )
    actions = model.sample_actions(action_h)
    frames = model.predict_visual_future(
        torch.rand(1, 2, 3, 224, 224), vis_ctx,
        num_frames=2, world_video_query_hiddens=wv_h, num_ode_steps=4,
    )["rgb"]
```

## Project Structure

```text
HALE-WAM/
├── configs/             12 Section 9.1 directories (single source of truth)
│   ├── layers/          attention and input-injection layer presets
│   ├── blocks/          reusable block definitions
│   ├── models/          strict Section 9.3 sequential model graphs
│   ├── losses/          loss node graphs and weights
│   ├── metrics/         registered console/TensorBoard metric selections
│   ├── data/            dataset specs + commercial license_policy.yaml
│   ├── processing/      preprocessing step configs
│   ├── training/        optimizer, schedule, and stage settings
│   ├── visualization/   visualizer configs
│   ├── logging/         loguru levels, intervals, and rotation
│   ├── pipelines/       stage DAGs (generate -> preprocess -> train -> eval -> viz)
│   └── recipes/         run recipes combining everything above
├── src/Navik_VLA/
│   ├── core/            registries, node graph builder, RecipeLoader, errors, config
│   ├── nn/              layers/, blocks/, and models/ (NavikVLM, DiT, Ouro, MoT)
│   ├── losses/          objectives and composite visual/geometry losses
│   ├── metrics/         quality, diagnostic, and performance metrics
│   ├── data/            datasets, WebDataset single cache, LicensePolicy
│   ├── training/        trainer, TeacherTargetAnnotator, Muon/EMA, checkpoints
│   ├── evaluation/      inference, rollouts, benchmarks
│   ├── visualization/   GIF/MP4 renderers, showcase, TensorBoard views
│   ├── dual_system/     System 2 / System 1 VLA package
│   ├── simulation/      MuJoCo BimanualPanda, RoboEval, and ALOHA tasks
│   ├── rl/              PPO/GRPO trainers, rollout buffers, VLM reward judges
│   ├── hub/             Hugging Face dataset and checkpoint publishers
│   └── cli/             hale-wam-* entry points and Navik_VLA.cli.run
├── tests/               1-to-1 mirrored tests + Section 9 layout guard
├── docs/                architecture, world model, lifting, RL, and Hub guides
├── project-page/        GitHub Pages site and engineering blog
├── technical_report/    arXiv LaTeX preprint (main.tex)
└── ext_pkgs/            RoboEval, mujoco_menagerie, DA3, MoGe, GeoCalib, RoboCasa
```

## Configuration

| Config | Kind | Summary |
|---|---|---|
| [`configs/models/navik_vlm.yaml`](configs/models/navik_vlm.yaml) | Model | Unified `NavikVLM` sequential graph (`model_dim: 32`, `num_layers: 4`, RoPE) |
| [`configs/models/dit.yaml`](configs/models/dit.yaml) | Model | Flow/MeanFlow `DiT` graph (`hidden_size: 48`, `num_layers: 2`) |
| [`configs/models/rgb_frame_predictor.yaml`](configs/models/rgb_frame_predictor.yaml) | Model | World-conditioned future RGB predictor (`hidden_size: 48`, `num_layers: 2`) |
| [`configs/models/vis_transformer.yaml`](configs/models/vis_transformer.yaml) | Model | Patch+pos ViT encoder (`model_dim: 32`, `num_layers: 2`) |
| [`configs/models/decoder_transformer.yaml`](configs/models/decoder_transformer.yaml) | Model | Stacked decoder with dense + MoE layers (`num_layers: 2`, RoPE) |
| [`configs/models/ouro_looped.yaml`](configs/models/ouro_looped.yaml) | Model | Weight-shared looped core (`num_layers: 1`, `effective_depth: 4`, `normalized_add`) |
| [`configs/recipes/decoder_transformer_prototype.yaml`](configs/recipes/decoder_transformer_prototype.yaml) | Recipe | End-to-end synthetic prototype recipe (`seed: 42`) |
| [`configs/recipes/ouro_looped_prototype.yaml`](configs/recipes/ouro_looped_prototype.yaml) | Recipe | End-to-end looped Ouro prototype recipe (`seed: 42`) |
| [`configs/data/license_policy.yaml`](configs/data/license_policy.yaml) | Policy | Strict commercial-permissive allowlist (`MIT`, `Apache-2.0`, `BSD`, `CC0`, tracked `ODC-By`/`CC-BY-4.0`) |

### Key Defaults

- **Optimization:** LoRA-only VLM adaptation, Muon (`match_rms_adamw`), EMA weights, and BF16 precision.
- **Control & World Modeling:** `70-DoF` unified 16-step `EmbodimentSlots`, `4` cross-attended action queries, 4-step MeanFlow DiT sampling, and late SE(3) `DepthActionConsistency`.
- **RL & Licensing:** `bc_warm_start: false`; training mixes allow only commercial-permissive datasets (`arete-robotics/egocentric-10k-actions-sample`, `RoboCOIN/*`, `cadene/droid_1.0.1`, `HuggingFaceVLA/libero`, native MuJoCo sim).

## Testing

```bash
.venv/bin/pytest -q tests/core/nodes/
.venv/bin/ruff check --ignore N999,N812,N806 src/Navik_VLA tests/ai_generated
.venv/bin/mypy src
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q
```

## References

- **Links:** [Project Page](https://basaanithanaveenkumar.github.io/HALE-WAM/) · [Engineering Blog](https://basaanithanaveenkumar.github.io/HALE-WAM/blog/) · [HTML Report](https://basaanithanaveenkumar.github.io/HALE-WAM/report/) · [LaTeX Preprint](technical_report/main.tex) · [Architecture Showcase](assets/hale_wam_showcase.webp)
- **Docs:** [Architecture](docs/architecture.md) · [Configuration](docs/configuration.md) · [World Model](docs/world_model.md) · [Spatial Lifting](docs/lifting.md) · [Dual System](docs/dual_system.md) · [VLM-Reward PPO](docs/vlm_ppo.md) · [Distributed](docs/distributed.md) · [HF Datasets](docs/hf_dataset.md)
- **Submodules:** [Hale-NeuralLens](ext_pkgs/Hale-NeuralLens) · [RoboEval](ext_pkgs/RoboEval) · [MuJoCo Menagerie](ext_pkgs/mujoco_menagerie) · [Depth-Anything-3](ext_pkgs/Depth-Anything-3) · [MoGe](ext_pkgs/MoGe) · [GeoCalib](ext_pkgs/GeoCalib) · [RoboCasa](ext_pkgs/robocasa)
- **Foundations:** MeanFlow (Geng et al.) · TPVFormer (Huang et al.)

## License

Released under the [MIT License](LICENSE). Submodules in [`ext_pkgs/`](ext_pkgs/) and external datasets retain their respective permissive licenses.
