# HALE-WAM Config Map

Every YAML file under `configs/` is validated by Pydantic (`StrictModel`). `configs/master/` and the other standalone presets remain self-contained, while the 3-stage tier folders (`pico/`, `nano/`, `base/`, `n_omni/`, `master_exp_lfm25_350m/`) inherit shared fragments from `configs/model/`, `configs/dataset/`, and `configs/training/`:

```text
configs/
├── base.yaml            # Canonical complete defaults (language_dream OFF, 9 frames @ 2fps = 4.5s, keep_last=1 best)
├── model/               # Reusable model architecture fragments (pico, nano, base, n_omni, master_exp_lfm25_350m)
├── dataset/             # Reusable dataset fragments (egocentric_pretrain, simulation_bc_midtrain)
├── training/            # Reusable training fragments (pretrain, midtrain, ppo, grpo)
├── master/              # 3-stage flagship pipeline (kept standalone): pretrain -> midtrain -> ppo / grpo (PE-Spatial-L14-448 + SLM4ALL-v1 135M, DiT 122M / Flow 60M)
├── master_exp_lfm25_350m/ # Experimental non-commercial master copy using LiquidAI/LFM2.5-350M (LFM Open License)
├── pico/                # 3-stage smallest pipeline: pretrain -> midtrain -> ppo / grpo (PE-Spatial-B16-512 86M + Qwen3.5-0.8B, DiT 43.1M / Flow 21.1M)
├── nano/                # 3-stage compact pipeline: pretrain -> midtrain -> ppo / grpo (PE-Spatial-B16-512 86M + MiniCPM5-1B, DiT 20.5M / Flow 10.3M)
├── base/                # 3-stage LoopLM pipeline: pretrain -> midtrain -> ppo / grpo (PE-Spatial-B16-512 86M + Ouro-1.4B, DiT 43.1M / Flow 21.1M)
├── n_omni/              # 3-stage Omni pipeline: pretrain -> midtrain -> ppo / grpo (LFM3-Omni-2B native multimodal, DiT 43.1M / Flow 21.1M)
├── rl/                  # Additional VLM-rewarded PPO/GRPO & MuJoCo Bimanual RL presets
├── rl_mujoco/           # Standard MuJoCo continuous-control RL baseline (ppo/base.yaml)
├── robots/              # Per-robot streaming & standalone configs (aloha_*, g1_*, libero_finetune.yaml)
├── droid/               # DROID single-episode geometry/flow/MoT & comparison studies
├── dual_system/         # Fast/slow dual-system presets (basic, lcb, dp_vla, hirt, robodual, dexvla, openhelix)
├── vita/                # VITA-WAM latent flow-matching toy benchmarks
├── examples/            # Focused backbone, lifting, projector, omni, MoT, SDE-flow & WebDataset recipes
└── smoke/               # CPU/GPU smoke, overfit & explicit Language Dream configs
```

## Directory Guide

| Path | Purpose | Run target / Command |
|---|---|---|
| `configs/base.yaml` | Complete baseline defaults (`StrictModel`, `language_dream.enabled: false`, `num_predict_frames: 9`, `keep_last: 1`) | `--config configs/base.yaml` |
| `configs/master/` | Flagship 3-stage recipe (`pretrain.yaml` -> `midtrain.yaml` -> `ppo.yaml` / `grpo.yaml`) | `make pretrain`, `make midtrain`, `make posttrain`, `make posttrain-grpo`, `make master` |
| `configs/pico/` | Smallest edge 3-stage recipe (`pe_spatial_base` `86.4M` + `qwen3.5-0.8b`, `21.1M` flow / `43.1M` DiT) | `make pretrain TIER=pico`, `make midtrain TIER=pico`, `make posttrain TIER=pico` |
| `configs/nano/` | Small edge 3-stage recipe (`pe_spatial_base` `86.4M` + `minicpm5-1b`, `10.3M` flow / `20.5M` DiT) | `make pretrain TIER=nano`, `make midtrain TIER=nano`, `make posttrain TIER=nano` |
| `configs/base/` | Looped-LM 3-stage recipe (`pe_spatial_base` `86.4M` + `ouro-1.4b`, `21.1M` flow / `43.1M` DiT) | `make pretrain TIER=base`, `make midtrain TIER=base`, `make posttrain TIER=base` |
| `configs/n_omni/` | Native Omni 3-stage recipe (`lfm3-omni-2b`, no lifting, `21.1M` flow / `43.1M` DiT) | `make pretrain TIER=n_omni`, `make midtrain TIER=n_omni`, `make posttrain TIER=n_omni` |
| `configs/rl/` | Standalone VLM-rewarded PPO/GRPO presets (`vlm_ppo*.yaml`, `bimanual*.yaml`) | `make vlm-ppo-smoke` |
| `configs/rl_mujoco/` | Standard MuJoCo PPO baseline (`base.yaml`) | `hale-wam-rl train --config configs/rl_mujoco/base.yaml` |
| `configs/robots/` | Per-robot streaming, BC, tokens & consistency configs (`aloha_*`, `g1_*`, `libero_finetune.yaml`) | `hale-wam-train --config configs/robots/aloha_pretrain.yaml` |
| `configs/droid/` | Single-episode geometry, MeanFlow, MoT & comparison benchmarks | `hale-wam-train --config configs/droid/droid_one_episode_geometry.yaml` |
| `configs/examples/` | Focused recipes (`omni*.yaml`, `lfm3_*`, `mot.yaml`, `sde_flow_depth_only.yaml`, `halo_vla_*.yaml`) | `--config configs/examples/<name>.yaml` |
| `configs/dual_system/` | Fast/slow dual-system presets (`lcb`, `dp_vla`, `hirt`, `robodual`, `openhelix`, ...) | `--config configs/dual_system/<preset>.yaml` |
| `configs/vita/` | VITA-WAM benchmark & toy configs | `hale-wam-vita-toy --config configs/vita/toy.yaml` |
| `configs/smoke/` | Overfit, single-sample & explicit Language Dream configs | `hale-wam-train --config configs/smoke/overfit.yaml` |
