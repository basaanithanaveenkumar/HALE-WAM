# HALE-WAM Config Map

Every YAML file under `configs/` is a **complete, self-contained config** (zero `inherits:` chains anywhere in `configs/`), organized cleanly by purpose with only `configs/base.yaml` at top level:

```text
configs/
├── base.yaml            # Canonical complete defaults (Language Dream OFF, consistency ON, per-epoch vis ON)
├── master/              # 4-stage pipeline: base, pretrain, midtrain, finetune
├── rl/                  # Post-training VLM-rewarded PPO/GRPO & MuJoCo Bimanual RL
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
| `configs/base.yaml` | Complete baseline defaults (`StrictModel`, `language.enabled: false`) | `--config configs/base.yaml` |
| `configs/master/` | End-to-end master stages (`pretrain`, `midtrain`, `finetune`; consistency ON) | `make pretrain`, `make midtrain`, `make finetune`, `make master` |
| `configs/rl/` | Post-training PPO/GRPO configs (`vlm_ppo*.yaml`, `bimanual*.yaml`) | `make posttrain`, `make vlm-ppo-smoke` |
| `configs/rl_mujoco/` | Standard MuJoCo PPO baseline (`base.yaml`) | `hale-wam-rl train --config configs/rl_mujoco/base.yaml` |
| `configs/robots/` | Per-robot streaming, BC, tokens & consistency configs (`aloha_*`, `g1_*`, `libero_finetune.yaml`) | `hale-wam-train --config configs/robots/aloha_pretrain.yaml` |
| `configs/droid/` | Single-episode geometry, MeanFlow, MoT & comparison benchmarks | `hale-wam-train --config configs/droid/droid_one_episode_geometry.yaml` |
| `configs/examples/` | Focused recipes (`omni*.yaml`, `lfm3_*`, `mot.yaml`, `sde_flow_depth_only.yaml`, `halo_vla_*.yaml`) | `--config configs/examples/<name>.yaml` |
| `configs/dual_system/` | Fast/slow dual-system presets (`lcb`, `dp_vla`, `hirt`, `robodual`, `openhelix`, ...) | `--config configs/dual_system/<preset>.yaml` |
| `configs/vita/` | VITA-WAM benchmark & toy configs | `hale-wam-vita-toy --config configs/vita/toy.yaml` |
| `configs/smoke/` | Overfit, single-sample & explicit Language Dream configs | `hale-wam-train --config configs/smoke/overfit.yaml` |
