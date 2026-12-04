# HALE-WAM

A compact world-action model (WAM). One causal transformer reads camera frames, robot state and an
instruction, and produces three things: a text reply, a 16-step action chunk (flow matching) and
predictions of future frames (a Diffusion Transformer trained with MeanFlow).

![HALE-WAM predicting on a DROID episode](assets/hale_wam_droid.gif)

*What the model does, step by step: observe, decode, write, imagine, act. Real model output at
training step 5,000 of 8,000, overfitting a single DROID episode, on a moment it was trained on.
Only predictions are shown, and the future frames still have blocky patches. It is an
illustration, not a benchmark.*

## How it works

```mermaid
flowchart LR
  CAM["camera frames"] --> VIT["vision encoder + projector"]
  STATE["robot state"] --> SENC["state encoder"]
  TEXT["instruction"] --> EMB["token embedding"]
  VIT & SENC & EMB --> DEC["multimodal transformer (causal decoder)"]
  DEC --> LM["language head: reply"]
  DEC -- "state at the action query" --> FLOW["flow-matching head: action chunk"]
  DEC -- "states at the frame queries and image tokens" --> DIT["DiT world model (MeanFlow): future frames"]
  PREV["previous frame (observed, then predicted)"] --> DIT
```

All tokens form one causal sequence: image patches, state, text, then one `<halo_world_video>`
query per future frame and one `<halo_action>` query. The heads read the decoder's output at
those positions. The frame predictor learns the *average* velocity of the flow (MeanFlow), so it
samples a frame in 4 network calls; the action head uses flow matching with 24 steps.

### Choosing the decoder

| Decoder | Config |
|---|---|
| single causal transformer (default) | nothing to set |
| [Mixture of Transformers](docs/mixture_of_transformers.md): context, world and action experts with one shared attention | `model.mot.enabled: true` |
| pretrained LLM | `model.llm.backbone: <name>` |

MoT has not been compared with the single decoder on any benchmark.

Details: [architecture](docs/architecture.md), [world model](docs/world_model.md),
[technical report](technical_report/main.tex).

## Installation

```bash
git clone https://github.com/basaanithanaveenkumar/HALE-WAM.git
cd HALE-WAM
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .          # use uv: it reads the HaleBlocks git source from pyproject.toml
```

**Requirements:** Python >= 3.10, PyTorch >= 2.0. A CUDA GPU is recommended. The EO-Data1.5M
dataset and the tokenizer are downloaded from the Hugging Face Hub on first use (set `HF_TOKEN`
for higher rate limits and for gated models).

---

## Running experiments

Every experiment starts from [`configs/base.yaml`](configs/base.yaml), which spells out every
setting with its default. Other configs `inherits:` it and change only what differs.

### The base config

| Setting | Value in `base.yaml` |
|---|---|
| Model width / decoder | 512, 8 layers, 16 heads, DeepSeekMoE (6 routed, top-2, 2 shared) |
| Vision | built-in ViT, 224 px, patch 16, 6 layers; `mlp` projector |
| Action | 32-dim actions and states, chunk of 16, flow-matching head (24 steps) |
| World model | DiT, 512 wide, 8 deep, 5 predicted frames (at least 5), MeanFlow with 4 sampling steps |
| Training | 5 epochs, batch 1 x 32 accumulation steps, lr 1e-4, weight decay 0.01, grad clip 1.0, action loss weight 2.0 |
| Data | EO-Data1.5M `interleave-temporal`, 2000 samples, 4 workers |
| Outputs | `checkpoints/`, TensorBoard in `runs/`, training GIFs every 10 steps |

The default model has about 176M trainable parameters. Positions in the decoder use RoPE.

**The world model gets no training from EO `interleave-temporal`.** Each of its images belongs to
one of the sample's questions (1 + 3 camera views + 2 in the samples checked), so there are no
future frames. Future frames come only from images that no question shows; for video prediction
use a video dataset (DROID or AIRoA MoMa).

### Commands

| Command | What it does |
|---|---|
| `hale-wam-train` | train (DDP on every CUDA GPU by default) |
| `hale-wam-infer` | chat with a checkpoint, or evaluate it on EO-Data1.5M |
| `hale-wam-showcase` | the animation above for any checkpoint, GIF and MP4 |
| `hale-wam-meanflow-film` | animation explaining MeanFlow, GIF and MP4 |
| `hale-wam-moma-episodes` | build `episodes.jsonl` for a MoMa clone |
| `hale-wam-profile` | latency and FLOPs per component |

### Multiple GPUs

DDP is the default: `hale-wam-train` starts one process per visible CUDA GPU. `--nproc N` changes
the number, `CUDA_VISIBLE_DEVICES` picks GPUs, and `torchrun` works for several machines.
`--batch_size` is per process. See [distributed training](docs/distributed.md).

### 1. Smoke tests

A small model, 16 EO samples, language and actions. About 1 minute on an Apple GPU.

```bash
hale-wam-train --config configs/overfit.yaml
```

`configs/smoke_one_sample.yaml` overfits one EO sample for longer, at 224 px. EO has no future
frames, so use the DROID run below to train the world model.

#### One DROID episode, with the world model

3 past frames and the robot state in, 5 future frames and the next 16 actions out. It needs one
episode of `lerobot/droid_100` (about 3 MB):

```bash
D=outputs/data/droid_one_episode
B=https://huggingface.co/datasets/lerobot/droid_100/resolve/v2.1
for f in meta/info.json meta/episodes.jsonl meta/tasks.jsonl data/chunk-000/episode_000000.parquet \
         videos/chunk-000/observation.images.exterior_image_1_left/episode_000000.mp4; do
  mkdir -p "$D/$(dirname "$f")" && curl -sfL -o "$D/$f" "$B/$f"
done

hale-wam-train --config configs/droid_one_episode.yaml       # single decoder
hale-wam-train --config configs/droid_one_episode_mot.yaml   # Mixture of Transformers
```

250 epochs (8,000 steps) take roughly 5 hours on an Apple GPU. Checkpoints and a GIF every 500
steps go to `outputs/experiments/`. To animate a checkpoint:

```bash
hale-wam-showcase --checkpoint outputs/experiments/droid_without_mot/<file>.pt \
  --dataset droid --droid_data_root outputs/data/droid_one_episode --output outputs/showcase/droid
```

### 2. Base experiment

```bash
# CUDA or Apple Silicon (the device is picked automatically)
hale-wam-train --config configs/base.yaml

# Short check of the full pipeline before a long run
hale-wam-train --config configs/base.yaml --max_samples 4 --epochs 1

# CPU (slow; training GIFs off)
hale-wam-train --config configs/base.yaml --device cpu --max_samples 1 --epochs 1 --vis_every 0
```

### 3. Variants

| Experiment | Command (`hale-wam-train --config ...`) | Needs |
|---|---|---|
| Mixture of Transformers decoder | `configs/examples/mot.yaml` | |
| Q-Former projector | `configs/halo_vla_qformer.yaml` | |
| Gated cross-attention projector | `configs/halo_vla_gated_xattn.yaml` | |
| Larger flow head, longer schedule | `configs/halo_vla_flow_matching.yaml` | batch 32: a large GPU |
| Dual-system VLA | `configs/dual_system/openhelix.yaml` (also `basic`, `lcb`, `dp_vla`, `hirt`, `robodual`, `dexvla`) | |
| Pretrained LLM decoder | `configs/examples/llm_qwen3_5_4b_base.yaml` (also `llm_gemma4_e4b`, `llm_cosmos_reason2_2b`) | `uv pip install -e '.[finetune]'`, model download |
| WebDataset shards | `configs/examples/webdataset.yaml` | `uv pip install -e '.[webdataset]'`, a DROID clone |

### 4. Your own experiment

Create `configs/my_run.yaml`:

```yaml
inherits: base.yaml
variant: my_run
model:
  world_model: {num_predict_frames: 8}   # at least 5
train:
  epochs: 20
  batch_size: 4
  checkpoint: {dir: checkpoints/my_run}
```

```bash
hale-wam-train --config configs/my_run.yaml
```

Command-line flags override the YAML, and `--model_option KEY=VALUE` sets any `HaloVLMConfig`
field. Unknown YAML keys are rejected at load time.

### 5. Local robot datasets

```bash
# AIRoA MoMa (local clone with episodes.jsonl + videos/; actions come from states/*.npy,
# and episodes without a state file are skipped by the action loss)
hale-wam-train --config configs/base.yaml --dataset moma --moma_data_root /path/to/moma

# DROID in LeRobot format
hale-wam-train --config configs/base.yaml --dataset droid --droid_data_root /path/to/droid_100
```

### 6. Outputs, resuming and evaluation

A run writes `halo_vla_epoch<N>.pt` and `run_config.yaml` (the resolved config) to the checkpoint
directory, GIFs to `<ckpt_dir>/vis_epoch<N>_step<M>/` and TensorBoard logs to `runs/`.
`train.checkpoint.every_n_steps` (`--save_every`) counts optimizer steps: a checkpoint is written
at the end of the epoch in which they pass, and after the last epoch.

```bash
# resume: --epochs is the new total
hale-wam-train --config configs/overfit.yaml \
  --resume checkpoints/halo_vla_epoch20.pt --epochs 21

# losses, perplexity and action MSE over the whole EO subset
hale-wam-infer --checkpoint checkpoints/halo_vla_epoch20.pt --mode dataset

# animation of what the model predicts for an EO sample (GIF and MP4)
hale-wam-showcase --checkpoint checkpoints/halo_vla_epoch5.pt --output outputs/showcase/run

# animation that explains MeanFlow on a 2-D toy
hale-wam-meanflow-film --output outputs/showcase/meanflow
```

### Useful flags

| Flag | Default | Description |
|---|---|---|
| `--max_samples` | 2000 | Dataset samples to use |
| `--batch_size`, `--grad_accum_steps` | 1, 1 | Effective batch is their product |
| `--num_predict_frames` | 5 | Future frames the world model predicts (at least 5) |
| `--visual_loss_weight` | 8.0 | Weight of the frame-prediction loss |
| `--perceptual_weight`, `--ssim_weight`, `--temporal_weight` | 0.1, 0.4, 0 | Anti-blur losses (0 = off) |
| `--val_fraction` | 0 | Share of samples held out for validation |
| `--vis_every` | 10 | GIFs every N optimizer steps (0 = off) |

Schema and every flag: [`docs/configuration.md`](docs/configuration.md).

---

## Project structure

```
src/Halo_VLA/
  cli/            command-line entry points (hale-wam-*)
  nn/             building blocks: attention, blocks, moe, mot, positional (RoPE), backbones, projectors, heads
  models/         HaloVLM, frame predictor (MeanFlow), vision encoders, LLM decoder
  training/       lean trainer, DDP launcher and session, losses, validation, checkpoints
  inference/      checkpoint loading, generation, chat, dataset evaluation
  dataloader/     EO-Data1.5M, DROID, AIRoA MoMa
  config/         HaloVLMConfig and the YAML run-config schema
  dual_system/    slow System 2 + fast System 1 variants
  profiling/      latency / FLOP profiling with stand-in modules
  visualization/  showcase (the architecture animation), meanflow (the explainer), decoding helpers
  metrics/ exceptions/ utils/
configs/          run configs
docs/             documentation
technical_report/ LaTeX source of the report
```

Profile a component without trained weights:

```bash
hale-wam-profile --component vla       # or vit, action, decoder; see --help
```

Reinforcement-learning code, tests and deployment code are not on `main`; they are on the
`backup/rl-and-tests` branch. Notebooks are on `backup/notebooks`.

## Documentation

| Page | Contents |
|---|---|
| [Getting started](docs/getting-started.md) | install, smoke test, first runs |
| [Architecture](docs/architecture.md) | diagrams and code layout |
| [Configuration](docs/configuration.md) | run configs, model fields, training flags |
| [World model](docs/world_model.md) | the DiT frame predictor and its losses |
| [Mixture of Transformers](docs/mixture_of_transformers.md) | the three-expert decoder |
| [Dual system](docs/dual_system.md) | System 2 / System 1 variants |
| [LLM backbones](docs/llm_backbone.md) | pretrained LLM decoders with LoRA |
| [Vision encoders and validation](docs/vision_encoders_and_validation.md) | SigLIP / CLIP, held-out metrics |
| [Distributed training](docs/distributed.md) | DDP, WebDataset |

## License

MIT, see [LICENSE](LICENSE).
