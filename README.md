# HALE-WAM

![HALE-WAM: one transformer that reads, acts and imagines. Inputs, the multimodal transformer and its three heads, drawn with real model output.](assets/hale_wam_banner.png)

A compact world-action model (WAM). One causal transformer reads camera frames, robot state and an
instruction, and produces three things: a text reply, a 16-step action chunk (flow matching) and
predictions of future frames (a Diffusion Transformer trained with MeanFlow).

![HALE-WAM predicting on a DROID episode](assets/hale_wam_droid.webp)

*What the model does, step by step: observe, decode, write, imagine, act. Real model output at
training step 8,000 of 8,000, overfitting a single DROID episode, on a moment it was trained on.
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

All tokens form one causal sequence, and each head reads the decoder's output at its own tokens.
The frame predictor samples a frame in 4 MeanFlow steps; the action head uses 24 flow-matching
steps. The decoder can be swapped for a [Mixture of Transformers](docs/mixture_of_transformers.md)
or a pretrained LLM.

## Quick start

```bash
git clone https://github.com/basaanithanaveenkumar/HALE-WAM.git
cd HALE-WAM
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .          # use uv: it reads the HaleBlocks git source from pyproject.toml

hale-wam-train --config configs/overfit.yaml     # smoke test, about 1 minute on an Apple GPU
hale-wam-train --config configs/base.yaml        # base experiment on EO-Data1.5M
```

Needs Python 3.10+ and PyTorch 2.0+; a CUDA GPU is recommended. To train the world model on
video, as in the animation above, see
[one DROID episode](docs/experiments.md#one-droid-episode-with-the-world-model). EO-Data has no
future frames, so it trains only language and actions.

## Commands

| Command | What it does |
|---|---|
| `hale-wam-train` | train (DDP on every CUDA GPU by default) |
| `hale-wam-infer` | chat with a checkpoint, or evaluate it |
| `hale-wam-showcase` | the animation above for a checkpoint (`--webp` for the sharp version) |
| `hale-wam-meanflow-film` | animation explaining MeanFlow |
| `hale-wam-moma-episodes` | build `episodes.jsonl` for a MoMa clone |
| `hale-wam-profile` | latency and FLOPs per component |

## Documentation

| Page | Contents |
|---|---|
| [Running experiments](docs/experiments.md) | base config, DROID run, variants, your own config, resuming, flags |
| [Getting started](docs/getting-started.md) | install and a Python smoke test |
| [Architecture](docs/architecture.md) | diagrams and code layout |
| [Configuration](docs/configuration.md) | run configs, model fields, training flags |
| [World model](docs/world_model.md) | the DiT frame predictor and its losses |
| [Mixture of Transformers](docs/mixture_of_transformers.md) | the three-expert decoder |
| [Dual system](docs/dual_system.md) | System 2 / System 1 variants |
| [DROID comparison](docs/droid_comparison.md) | MoT, sampler steps and a VITA head: speed against accuracy |
| [VITA-WAM walkthrough](docs/vita_wam_walkthrough.md) | VITA flow matching explained, with a CPU toy (`hale-wam-vita-toy`) |
| [LLM backbones](docs/llm_backbone.md) | pretrained LLM decoders with LoRA |
| [Vision encoders and validation](docs/vision_encoders_and_validation.md) | SigLIP / CLIP, held-out metrics |
| [Distributed training](docs/distributed.md) | DDP, WebDataset |
| [Technical report](technical_report/main.tex) | LaTeX source |

Reinforcement-learning, test and deployment code are on the `backup/rl-and-tests` branch;
notebooks are on `backup/notebooks`.

## License

MIT, see [LICENSE](LICENSE).
