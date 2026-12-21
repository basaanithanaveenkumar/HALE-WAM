<div align="center">

<img src="assets/hale_wam_icon.svg" alt="HALE-WAM icon" width="84" height="84">

# HALE-WAM

### One transformer that **reads**, **acts** and **imagines**.

A compact world-action model in **175.8M parameters**: it talks, moves a robot arm and
dreams the next frames, all from the same stream of tokens.

[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Project page](https://img.shields.io/badge/project%20page-live-C8102E)](https://basaanithanaveenkumar.github.io/HALE-WAM/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-hale--wam--tpvformer-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/naveenkumarbasaanitha/hale-wam-tpvformer)
[![arXiv Bundle](https://img.shields.io/badge/arXiv%20bundle-Technical%20Report-B31B1B)](technical_report/main.tex)
[![Technical report](https://img.shields.io/badge/technical%20report-HTML-444)](https://basaanithanaveenkumar.github.io/HALE-WAM/report/)

[**Project page**](https://basaanithanaveenkumar.github.io/HALE-WAM/) ·
[**Hugging Face**](https://huggingface.co/naveenkumarbasaanitha/hale-wam-tpvformer) ·
[**Technical report (arXiv LaTeX)**](technical_report/main.tex) ·
[**arXiv Upload Bundle**](technical_report/arxiv_submission.tar.gz) ·
[**Technical report (HTML)**](https://basaanithanaveenkumar.github.io/HALE-WAM/report/) ·
[**Quick start**](#-quick-start) ·
[**Stage trainings**](#-stage-by-stage-training) ·
[**Docs**](#-documentation)

</div>

---

## Architecture Overview (Nimbus)

![HALE-WAM Nimbus Architecture Overview](assets/hale_wam_architecture.png)

## Watch it think

![HALE-WAM architecture walkthrough showcase](assets/hale_wam_showcase.webp)

Five steps, left to right: **observe → decode → write → imagine → act.**
Real model output at training step 8,000 of 8,000, overfitting a single DROID episode, on a moment
it was trained on. Only predictions are shown, and the future frames still have blocky patches.
It is an illustration, not a benchmark.

### Architecture Animations (With Omni, Without Omni, Depth Consistency, MoT, Dual-System)

Every supported HALE-WAM architecture variant can also be rendered via `hale-wam-showcase --config <yaml> --webp` (shown below over MuJoCo ALOHA `TransferTask` rollouts; interactive tabs live on the [project page](https://basaanithanaveenkumar.github.io/HALE-WAM/#model)):

| Architecture | Config | Walkthrough Animation |
|---|---|---|
| **Without Omni · TPVFormer 3-D Tri-Planes** (`FastViT-T8` + `xy/xz/yz` projectors + `SLM4ALL-v1` LoRA + `<act_*>`) | [`configs/nimbus/base.yaml`](configs/nimbus/base.yaml) | [![Without Omni TPVFormer](assets/hale_wam_without_omni_tpv.webp)](assets/hale_wam_without_omni_tpv.webp) |
| **Without Omni · Plain 2-D MLP** (`FastViT-T8` + single projector + `LFM3-1.7B` LoRA) | [`configs/examples/lfm3_fastvit_t8.yaml`](configs/examples/lfm3_fastvit_t8.yaml) | [![Without Omni 2-D MLP](assets/hale_wam_without_omni_2d.webp)](assets/hale_wam_without_omni_2d.webp) |
| **With Omni · Native (`LFM3-Omni-2B`, No Lifting)** (`vision_tower -> native multi_modal_projector`) | [`configs/examples/omni.yaml`](configs/examples/omni.yaml) | [![With Omni Native](assets/hale_wam_omni.webp)](assets/hale_wam_omni.webp) |
| **With Omni + Pre-Projector 3-D Lifting** (`Omni vision_tower -> BEVFormer -> native projector`) | [`configs/examples/omni_lift.yaml`](configs/examples/omni_lift.yaml) | [![With Omni Lift](assets/hale_wam_omni_lift.webp)](assets/hale_wam_omni_lift.webp) |
| **With Depth-Action Consistency** (`MeanFlow RGB+Depth DiT` + `SE(3) FK Depth-Warp Loop`) | [`configs/nimbus/base.yaml`](configs/nimbus/base.yaml) | [![Depth Action Consistency](assets/hale_wam_depth_consistency.webp)](assets/hale_wam_depth_consistency.webp) |
| **Mixture of Transformers (MoT)** (`3 experts: context · world · action`) | [`configs/examples/mot.yaml`](configs/examples/mot.yaml) | [![Mixture of Transformers](assets/hale_wam_mot.webp)](assets/hale_wam_mot.webp) |
| **Dual-System VLA** (`System 2 VLM -> <ACT> latent -> System 1 Flow Policy`) | [`configs/dual_system/basic.yaml`](configs/dual_system/basic.yaml) | [![Dual-System VLA](assets/hale_wam_dual_system.webp)](assets/hale_wam_dual_system.webp) |

## Why it is interesting

| | |
|---|---|
|  **It talks** | A text reply, decoded token by token like any language model. |
|  **It acts** | A 16-step action chunk from a flow-matching head (24 Euler steps). |
|  **It imagines** | Future frames from a Diffusion Transformer trained with **MeanFlow**: a frame in just 4 sampling steps. |
|  **One sequence** | Images, state, text, `<halo_action>` and `<halo_world_video>` tokens share one causal stream; each head reads the decoder at its own tokens. |
|  **Swappable decoder** | Built-in transformer, a [Mixture of Transformers](docs/mixture_of_transformers.md), or a pretrained LLM with LoRA. |
|  **See inside** | Every block is drawn and linked to its code with [Hale-NeuralLens](#-see-inside-the-network). |

## Dream the language

No images? HALE-WAM can still imagine. Give it plain text and it learns to **dream what comes
next**: the words through the language head, and, through MeanFlow, **pictures of those words
typed on a white background**.

```text
<image>  context words  <halo_world_video> ×5  the next five chunks of words
 white       read as tokens   dreamed from the context       next-token loss
```

```bash
hale-wam-train --config configs/smoke/language_dream_smoke.yaml        # CPU smoke test on TinyStories
hale-wam-dream --checkpoint checkpoints/halo_vla_epoch5.pt \
    --text "One day, a little girl named Lily found a needle in her room."
```

Streams from the Hub too. Details in [docs/language_dream.md](docs/language_dream.md).

## 🔍 See inside the network

HALE-WAM is drawn with **[Hale-NeuralLens](https://github.com/basaanithanaveenkumar/Hale-NeuralLens)**,
included here as a submodule in [`ext_pkgs/`](ext_pkgs/). Click a block to read its class, click a
line of code to jump to the block it builds.

![HALE-WAM in Hale-NeuralLens: the diagram on the left, linked to the code on the right](assets/hale_wam_neurallens.png)

```bash
git submodule update --init --depth 1 ext_pkgs/Hale-NeuralLens
uv pip install -e 'ext_pkgs/Hale-NeuralLens[torch]'
neurallens show ext_pkgs/Hale-NeuralLens/examples/halewam_out/graph.json --view code
```

## ⚡ Quick start

```bash
git clone --recurse-submodules https://github.com/basaanithanaveenkumar/HALE-WAM.git
cd HALE-WAM
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .          # use uv: it reads the HaleBlocks git source from pyproject.toml

hale-wam-train --config configs/smoke/overfit.yaml     # smoke test, about 1 minute on an Apple GPU
hale-wam-train --config configs/base.yaml        # base experiment on EO-Data1.5M
```

Needs Python 3.12+ and PyTorch 2.0+; a CUDA GPU is recommended. To train the world model on video,
as in the animation above, see
[one DROID episode](docs/experiments.md#one-droid-episode-with-the-world-model). EO-Data has no
future frames, so it trains only language and actions.

## 🚀 Stage-by-Stage Training

Link CLI scripts into `.venv/bin` once:

```bash
make install-scripts
```

> **Apple Silicon (MPS) note:** For the TPVFormer + SLM4ALL-v1 model in Stages 1–3, pass `--batch_size 1 --grad_accum_steps 8` if memory is tight.

### Stage 1 — Pretrain (Human Egocentric Video: `jesbu1/egodex_rfm`)

```bash
# Default suites:
#   - `configs/nimbus/`                 (VisionPsy2-490M, LoRA r=120/108/94/81)
#   - `configs/nimbus_qwen35_0_8B/`     (Qwen3.5-0.8B, LoRA r=124/110/97/84)
#   - `configs/nimbus_smoke/` & `configs/nimbus_qwen35_0_8B_smoke/` (1-episode, 1-task overfit + GPU gap monitor)
make pretrain

# Apple Silicon (MPS)
uv run --no-sync hale-wam-train \
  --config configs/nimbus/pretrain.yaml \
  --llm_dtype bfloat16 \
  --batch_size 1 \
  --grad_accum_steps 8
```

### Stage 2 — Midtrain (MuJoCo ALOHA Behavior Cloning: `simulation_bc`)

```bash
# Default Makefile target (warm-started from Stage 1)
make midtrain PRETRAIN_CKPT=outputs/experiments/nimbus_pretrain/halo_vla_best.pt

# Apple Silicon (MPS)
uv run --no-sync hale-wam-train \
  --config configs/nimbus/midtrain.yaml \
  --llm_dtype bfloat16 \
  --batch_size 1 \
  --grad_accum_steps 8 \
  --init_from outputs/experiments/nimbus_pretrain/halo_vla_best.pt
```

### Stage 3 — Finetune / SFT (Robot Streaming Dataset)

```bash
# Default Makefile target (ROBOT=aloha by default, or pass ROBOT=g1)
make finetune MIDTRAIN_CKPT=outputs/experiments/nimbus_midtrain/halo_vla_best.pt ROBOT=aloha

# Apple Silicon (MPS)
uv run --no-sync hale-wam-train \
  --config configs/nimbus/midtrain.yaml \
  --hf_robot aloha \
  --llm_dtype bfloat16 \
  --batch_size 1 \
  --grad_accum_steps 8 \
  --init_from outputs/experiments/nimbus_midtrain/halo_vla_best.pt

# Or run Stages 1 -> 2 -> 3 sequentially with defaults:
make nimbus
```

### Stage 4 — Post-training (MuJoCo RL + Pluggable VLM Reward)

Runs VLM judge fidelity probe → direct PPO/GRPO → default GIF visualization (`bc_warm_start: false`, no BC warm-start in RL):

```bash
make vlm-ppo-small    # Fast 80-step VLM-PPO (configs/rl/vlm_ppo_small.yaml)
make vlm-grpo-small   # Fast 80-step VLM-GRPO (configs/rl/vlm_grpo_small.yaml)
make posttrain        # Full 40-iteration nimbus VLM-PPO (configs/nimbus/ppo.yaml or configs/rl/vlm_ppo_nimbus.yaml)
```

Every epoch and RL run writes TensorBoard logs (`tb/`), GPU utilization & gap tables (`train.log` + `gpu_utilization.json`), plus `quadrant.gif`, `rollout_model_view.gif`, and `rollout_task.gif` by default.

### Monitoring, Inference Profiling & Hugging Face Hub

```bash
# TensorBoard
uv run --no-sync tensorboard --logdir outputs/experiments/nimbus_pretrain/tb
uv run --no-sync tensorboard --logdir outputs/vlm_ppo_small/tb

# Inference-only latency & FLOPs profiling (excludes training-only world-model/consistency heads)
uv run --no-sync hale-wam-profile --config configs/nimbus/pretrain.yaml --inference-only --batch-size 1 --device mps

# Publish stage checkpoints, resolved configs, and GIFs to Hugging Face Hub
uv run --no-sync hale-wam-publish checkpoints --repo-id naveenkumarbasaanitha/hale-wam-tpvformer
```

Pretrained checkpoints, resolved configs, metrics, and rollouts are hosted on **[Hugging Face (`naveenkumarbasaanitha/hale-wam-tpvformer`)](https://huggingface.co/naveenkumarbasaanitha/hale-wam-tpvformer)**.

##  Commands

| Command | What it does |
|---|---|
| `hale-wam-train` | train Stages 1–3 (`make pretrain` / `midtrain` / `finetune`, DDP on CUDA by default) |
| `hale-wam-vlm-ppo` | run direct MuJoCo ALOHA RL post-training (no BC warm-start by default) with pluggable VLM reward judges (PPO or GRPO) |
| `hale-wam-publish` | push per-robot streaming datasets or multi-stage checkpoints + configs to HF Hub |
| `hale-wam-infer` | chat with a checkpoint, or evaluate it |
| `hale-wam-dream` | continue a text: the next words and the pictures of them |
| `hale-wam-showcase` | the animation above for a checkpoint (`--webp` for the sharp version) |
| `hale-wam-meanflow-film` | animation explaining MeanFlow |
| `hale-wam-moma-episodes` | build `episodes.jsonl` for a MoMa clone |
| `hale-wam-profile` | latency and FLOPs per component (`--inference-only` excludes training heads) |

## 📚 Documentation

| Page | Contents |
|---|---|
| [Running experiments](docs/experiments.md) | base config, DROID run, variants, your own config, resuming, flags |
| [Getting started](docs/getting-started.md) | install and a Python smoke test |
| [Architecture](docs/architecture.md) | diagrams and code layout |
| [Configuration](docs/configuration.md) | run configs, model fields, training flags |
| [World model](docs/world_model.md) | the DiT frame predictor and its losses |
| [Dream the language](docs/language_dream.md) | text-only training, streaming, `hale-wam-dream` |
| [Mixture of Transformers](docs/mixture_of_transformers.md) | the three-expert decoder |
| [Dual system](docs/dual_system.md) | System 2 / System 1 variants |
| [DROID comparison](docs/droid_comparison.md) | MoT, sampler steps and a VITA head: speed against accuracy |
| [VITA-WAM walkthrough](docs/vita_wam_walkthrough.md) | VITA flow matching explained, with a CPU toy (`hale-wam-vita-toy`) |
| [LLM backbones](docs/llm_backbone.md) | pretrained LLM decoders (`LFM3-1.7B`, `LFM3-1.7B-Base`) with LoRA |
| [Omni backbone](docs/omni_backbone.md) | `LFM3-Omni-2B` with no-lift default &amp; optional pre-projector lifting |
| [Vision encoders and validation](docs/vision_encoders_and_validation.md) | FastViT, SigLIP, DINOv2, InternViT-300M, held-out metrics |
| [Spatial lifting](docs/lifting.md) | all 8 Halos-lift 2D→BEV lifters and TensorBoard diagnostics |
| [VLM-reward PPO](docs/vlm_ppo.md) | plug-and-play VLM reward judges (`LFM3-VL-2B`, Qwen-VL, SmolVLM2) |
| [Distributed training](docs/distributed.md) | DDP, WebDataset |
| [Model checkpoints on the Hub](https://huggingface.co/naveenkumarbasaanitha/hale-wam-tpvformer) | Stage 1–4 checkpoints, resolved `run_config.yaml`, metrics, and rollout GIFs |
| [Dataset on the Hub](docs/hf_dataset.md) | separate per-robot streaming datasets (`hale-wam-aloha`, `hale-wam-g1`, `hale-wam-droid`, and all `libero` suites via `configs/robots/libero_finetune.yaml`) |
| [Blog](https://basaanithanaveenkumar.github.io/HALE-WAM/blog/) | topic-grouped engineering posts (source: `docs/blog/`) |
| [Technical report (HTML)](https://basaanithanaveenkumar.github.io/HALE-WAM/report/) | web technical report (source: `project-page/report/`) |
| [Technical report (arXiv LaTeX)](technical_report/main.tex) | arXiv LaTeX preprint + [style](technical_report/deepseek_style.sty) + [arXiv upload bundle](technical_report/arxiv_submission.tar.gz) (`make -C technical_report bundle`) |

Reinforcement-learning, test and deployment code are on the `backup/rl-and-tests` branch;
notebooks are on `backup/notebooks`.

## Package Structure & Data Flow

![HALE-WAM Refactored Package Architecture](assets/hale_wam_refactored_architecture.png)

`src/Halo_VLA/` is organized into modular, registry-driven packages (mapped in [`docs/refactor_map.md`](docs/refactor_map.md)):

```text
src/Halo_VLA/
  core/            12 registries, builder, config schemas, prompts, exceptions, device
  nn/
    layers/        single operations (attention, embeddings, positional, moe, mot, vita)
    blocks/        composable blocks (transformer/DiT blocks, heads, projectors, lifting)
    models/        complete networks (HaloVLM, DiT, DecoderTransformer, MoT, VITA)
  losses/
    objectives/    geometry, optical flow, temporal gradient, vita losses
    regularizers/  residual penalty
    composite/     visual prediction composite loss helpers
  metrics/
    quality/       action & geometry metrics
    diagnostics/   parameter count & health diagnostics
    performance/   latency & profiling helpers
  data/            datasets, generation/caches, camera calibration, action tokens
  training/        Stage 1–3 trainer, optimizers, schedules, checkpoints, warm start
  evaluation/      inference, rollouts, benchmarks, smoke summary
  visualization/   GIF/MP4 renderers, showcase, TensorBoard views
  logging_utils/   loguru + TensorBoard setup & GPU utilization monitor
  cli/             thin entry points (all 21 hale-wam-* commands)
  dual_system/     System 2 / System 1 VLA package
  simulation/      MuJoCo environments, tasks, assets, scripted experts
  rl/              PPO/GRPO trainers, policies, rollout buffers, VLM judges
  hub/             Hugging Face streaming & checkpoint publishers
```

```mermaid
flowchart LR
  D["data/ (datasets, caches, camera)"] --> M["nn/models/ (HaloVLM, VITA, MoT)"]
  C["core/ (registries, config, prompts)"] --> M
  M --> L["losses/ (objectives, regularizers, composite)"]
  M --> T["training/ (Stages 1–3)"]
  T --> RL["rl/ (Stage 4 PPO/GRPO + VLM judge)"]
  SIM["simulation/ (MuJoCo tasks)"] --> RL
  T --> E["evaluation/ (rollouts, probes)"]
  RL --> E
  E --> MET["metrics/ (quality, diagnostics, perf)"]
  E --> V["visualization/ (GIF, MP4, TB)"]
  LOG["logging_utils/ (loguru + TB)"] --> T
```

### Adding a component

Register any new layer, block, model, loss, metric, dataset, loader, processor, generator, visualizer, optimizer, or schedule in `Halo_VLA.core.registry` and build it from config:

```python
from Halo_VLA.core.builder import build_from_config
from Halo_VLA.core.registry import LAYERS

@LAYERS.register_module("my_layer")
class MyLayer(nn.Module):
    def __init__(self, dim: int): ...

layer = build_from_config(LAYERS, {"type": "my_layer", "dim": 64})
```

## License

MIT, see [LICENSE](LICENSE). Third-party sources in [`ext_pkgs/`](ext_pkgs/) keep their own licenses.
