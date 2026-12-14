<div align="center">

<img src="assets/hale_wam_icon.svg" alt="HALE-WAM icon" width="84" height="84">

# HALE-WAM

### One transformer that **reads**, **acts** and **imagines**.

A compact world-action model in **175.8M parameters**: it talks, moves a robot arm and
dreams the next frames, all from the same stream of tokens.

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Project page](https://img.shields.io/badge/project%20page-live-C8102E)](https://basaanithanaveenkumar.github.io/HALE-WAM/)
[![Technical report](https://img.shields.io/badge/technical%20report-read-444)](https://basaanithanaveenkumar.github.io/HALE-WAM/report/)

[**Project page**](https://basaanithanaveenkumar.github.io/HALE-WAM/) ·
[**Technical report**](https://basaanithanaveenkumar.github.io/HALE-WAM/report/) ·
[**Quick start**](#-quick-start) ·
[**Docs**](#-documentation)

</div>

---

## Watch it think

![HALE-WAM predicting on a DROID episode](assets/hale_wam_droid.webp)

Five steps, left to right: **observe → decode → write → imagine → act.**
Real model output at training step 8,000 of 8,000, overfitting a single DROID episode, on a moment
it was trained on. Only predictions are shown, and the future frames still have blocky patches.
It is an illustration, not a benchmark.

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
hale-wam-train --config configs/language_dream_smoke.yaml        # CPU smoke test on TinyStories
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

hale-wam-train --config configs/overfit.yaml     # smoke test, about 1 minute on an Apple GPU
hale-wam-train --config configs/base.yaml        # base experiment on EO-Data1.5M
```

Needs Python 3.10+ and PyTorch 2.0+; a CUDA GPU is recommended. To train the world model on video,
as in the animation above, see
[one DROID episode](docs/experiments.md#one-droid-episode-with-the-world-model). EO-Data has no
future frames, so it trains only language and actions.

##  Commands

| Command | What it does |
|---|---|
| `hale-wam-train` | train (DDP on every CUDA GPU by default) |
| `hale-wam-infer` | chat with a checkpoint, or evaluate it |
| `hale-wam-dream` | continue a text: the next words and the pictures of them |
| `hale-wam-showcase` | the animation above for a checkpoint (`--webp` for the sharp version) |
| `hale-wam-meanflow-film` | animation explaining MeanFlow |
| `hale-wam-moma-episodes` | build `episodes.jsonl` for a MoMa clone |
| `hale-wam-profile` | latency and FLOPs per component |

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
| [Dataset on the Hub](docs/hf_dataset.md) | separate per-robot streaming datasets (`hale-wam-aloha`, `hale-wam-g1`, `hale-wam-droid`) |
| [Blog](https://basaanithanaveenkumar.github.io/HALE-WAM/blog/) | topic-grouped engineering posts (source: `docs/blog/`) |
| [Technical report](https://basaanithanaveenkumar.github.io/HALE-WAM/report/) | the architecture, samplers and the one-episode experiment, with figures (source: `project-page/report/`) |
| [LaTeX report](technical_report/main.tex) | LaTeX source |

Reinforcement-learning, test and deployment code are on the `backup/rl-and-tests` branch;
notebooks are on `backup/notebooks`.

## License

MIT, see [LICENSE](LICENSE). Third-party sources in [`ext_pkgs/`](ext_pkgs/) keep their own licenses.
