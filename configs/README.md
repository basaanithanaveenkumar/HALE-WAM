# HALE-WAM Config Map

Every training and RL config lives under `configs/`. To make backtracking simple, the master training pipeline uses a **flat 2-hop inheritance tree** (`stage -> master/base.yaml -> base.yaml`), and you can inspect any file's exact resolution chain with:

```bash
make trace CONFIG=configs/master/finetune.yaml
```

## Inheritance Graph

```text
configs/base.yaml                          # Global schema defaults (Language Dream OFF, consistency ON, per-epoch vis ON)
└── configs/master/base.yaml               # Master Base: LFM3 + LoRA + SigLIP + TPVFormer Tri-Planes (3 projectors) + Flow/Tokens + MeanFlow + Consistency
    ├── configs/master/pretrain.yaml       # Stage 1: LFM3-1.7B-Base, flow, human egocentric hand video (jesbu1/egodex_rfm)
    ├── configs/master/midtrain.yaml       # Stage 2: LFM3-1.7B, flow + universal action tokens (both), simulation BC (ALOHA)
    └── configs/master/finetune.yaml       # Stage 3: LFM3-1.7B, flow + universal action tokens (both), hf_stream finetune split (lr=5e-5)

configs/rl/vlm_ppo.yaml                    # Base VLM-rewarded PPO/GRPO config (LiquidAI/LFM3-VL-2B)
├── configs/rl/vlm_ppo_master.yaml         # Stage 4: Post-training VLM PPO from the master pipeline
├── configs/rl/vlm_grpo_small.yaml         # Fast VLM-rewarded GRPO simulation post-training preset
├── configs/rl/vlm_ppo_smoke.yaml          # Quick end-to-end smoke check
└── configs/rl/vlm_ppo_sim_height.yaml     # Ground-truth simulator-height baseline
```

## Directory Guide

| Path | Purpose | Run target / Command |
|---|---|---|
| `configs/base.yaml` | Schema defaults (`StrictModel`, `language.enabled: false`) | `--config configs/base.yaml` |
| `configs/master/` | End-to-end master configs (pretrain → midtrain → finetune; consistency enabled by default) | `make pretrain`, `make midtrain`, `make finetune`, `make master` |
| `configs/rl/` | Post-training PPO configs (`vlm_ppo*.yaml`, `bimanual.yaml`) | `make posttrain`, `make vlm-ppo-smoke` |
| `configs/examples/` | Focused feature recipes (`omni*.yaml`, `lfm3_*`, `mot.yaml`, `llm_*`) | `--config configs/examples/<name>.yaml` |
| `configs/dual_system/` | Fast/slow dual-system presets (`lcb`, `dp_vla`, `hirt`, `robodual`, ...) | `--config configs/dual_system/<preset>.yaml` |
| `configs/rl_mujoco/` | Standard MuJoCo PPO baseline (`ppo.yaml`) | `hale-wam-rl train --config configs/rl_mujoco/ppo.yaml` |
| `configs/vita/` | VITA-WAM benchmark & toy configs | `hale-wam-vita-toy --config configs/vita/toy.yaml` |
| Top-level `aloha_*.yaml`, `g1_*.yaml` | Per-robot streaming & standalone consistency presets | `hale-wam-train --config configs/aloha_pretrain.yaml` |
| Top-level `droid_one_episode*.yaml` | Single-episode geometry, MeanFlow, and MoT studies | `hale-wam-train --config configs/droid_one_episode_geometry.yaml` |
| Top-level `language_dream*.yaml` | Explicit Language Dream runs (only active when explicitly run) | `hale-wam-train --config configs/language_dream_smoke.yaml` |
