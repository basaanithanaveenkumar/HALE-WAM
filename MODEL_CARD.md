---
license: mit
language:
  - en
pipeline_tag: robotics
library_name: pytorch
tags:
  - vla
  - world-model
  - flow-matching
  - meanflow
  - robotics
  - bimanual-panda
  - roboeval
  - muon
  - lora
---

# HALE-WAM

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/basaanithanaveenkumar/HALE-WAM/blob/main/LICENSE)
[![Code](https://img.shields.io/badge/GitHub-HALE--WAM-141926.svg)](https://github.com/basaanithanaveenkumar/HALE-WAM)
[![Project Page](https://img.shields.io/badge/Project%20Page-live-C8102E)](https://basaanithanaveenkumar.github.io/HALE-WAM/)
[![Precision](https://img.shields.io/badge/Precision-BF16%20%2F%20Muon-0f766e.svg)](#training-procedure)

**HALE-WAM** (`Navik_VLA`) is an open, MIT-licensed PyTorch Vision-Language-Action and World-Action Model uniting language reasoning, flow-matching continuous control, and MeanFlow RGB+Depth world modeling across multi-embodiment robotics.

Instead of training separate vision, planning, and dynamics models, HALE-WAM interleaves multi-camera RGB frames, proprioceptive state, instructions, 24 `<halo_world_video>` tokens, and 4 `<halo_action>` query tokens in a single causal sequence adapted with **LoRA-only** weights and the **Muon** optimizer.

> **Release status:** Under active development. Checkpoints in `naveenkumarbasaanitha/hale-wam-checkpoints` are **stage checkpoints under development**, published via the stage-gated publisher (`hale-wam-publish`). Final large-scale downstream benchmark tables are **not yet published**.

---

## Model Suites

| Suite | Config | VLM Backbone | Adaptation | Action / World Heads | Stage / Dataset |
| --- | --- | --- | --- | --- | --- |
| Nimbus (Base) | `configs/nimbus/base.yaml` | `VisionPsy2-490M` | LoRA (`r=32`) | `action_dim=14`, MeanFlow DiT (`rgb`) | `hf_stream` (`aloha`) |
| Nimbus (Pretrain) | `configs/nimbus/pretrain_mix.yaml` | `Qwen3.5-0.8B` | LoRA (`r=32`) | `action_dim=70`, MeanFlow DiT (`rgb+depth+dino`) | `pretrain_mix` (Apache-2.0 egocentric) |
| Nimbus (Midtrain) | `configs/nimbus/midtrain.yaml` | `Qwen3.5-0.8B` | LoRA (`r=32`) | `action_dim=70`, `ego_motion`, `depth_action` | `simulation_bc` (ALOHA 3-cam) |
| Nimbus (RL) | `configs/nimbus/ppo.yaml` | `midtrain` trunk | LoRA (`r=81`) | PPO, `bc_warm_start: false`, VLM judge | ALOHA `hurdle_transfer` |
| Qwen3.5 | `configs/nimbus_qwen35_0_8B/{pretrain_mix,midtrain}.yaml` | `Qwen3.5-0.8B` | LoRA (`r=32`) | `action_dim=70`, `depth_action` | `pretrain_mix` / `simulation_bc` |
| SmolVLM2 | `configs/nimbus_smolvlm2_256M/base.yaml` | `SmolVLM2-256M` | LoRA (`r=32`) | `action_dim=14`, MeanFlow DiT (`rgb`) | Base config |
| TPVFormer | `configs/nimbus_tpv/base.yaml` | `slm4all-v1` | LoRA (`r=32`) | `pe_spatial_large` + `[12, 12, 4]` tri-planes | Base 3-D lifting config |
| RoboEval (RL) | `configs/roboeval/ppo.yaml` | `midtrain` trunk | LoRA | PPO, `bc_warm_start: false`, `vlm_rating` | `BimanualPanda` `lift_pot` (16-DoF) |

---

## Architecture

```mermaid
flowchart LR
    IN["Multi-Camera RGB\n+ Proprioception + Text"] --> VIS["Vision Encoder\n+ Projector / TPVFormer 3-D"]
    VIS --> STREAM["Unified Causal Stream\n<image> <state> text <halo_world_video>x24 <act>x4"]
    STREAM --> VLM["LoRA VLM Backbone (bf16)\nQwen3.5-0.8B / VisionPsy2-490M / SmolVLM2-256M"]
    VLM --> LM["Language & <act_*>\nToken Head"]
    VLM --> ACT["FlowActionDecoder\n4 cross-attn q's -> 16-step 70-DoF"]
    VLM --> DIT["MeanFlow DiT\nRGB + Metric Depth + DINOv2 REPA"]
    ACT --> CONS["Late SE(3)\nDepthActionConsistency"]
    DIT --> CONS
```

- **Unified World-Action Stream:** Single causal sequence decoded jointly by language, flow-matching action, and 4-step MeanFlow DiT heads.
- **3-D Lifting & Alignment:** Optional TPVFormer tri-planes (`xy`/`xz`/`yz`), DINOv2 REPA alignment, 6-DoF ego-motion prediction, and late SE(3) `DepthActionConsistency` (`detach_depth: true`).
- **Single-Cache Teacher Targets:** `TeacherTargetAnnotator` embeds frozen DINOv2 and DA3 targets once inside WebDataset shards (`data/webdataset/`) for 0 MB teacher VRAM during training.

---

## Training Procedure

HALE-WAM follows a 3-stage pipeline using only commercial-permissive datasets (`configs/data/license_policy.yaml`) and native MuJoCo simulation:

1. **Stage 1 — Pretrain (`pretrain_mix`):** Trains on Apache-2.0 egocentric human action data (`arete-robotics/egocentric-10k-actions-sample`) with `rgb + depth + dino` targets, `conv_decoder` + `dysample` upsampling, LoRA-only adaptation (`r=32`, `alpha=64`), and Muon (`match_rms_adamw`, `momentum=0.98`, `ns_steps=5`).
2. **Stage 2 — Midtrain (`simulation_bc`):** Initializes from the pretrain checkpoint and trains on MuJoCo multi-task 3-camera BC data with `ego_motion` and late SE(3) `DepthActionConsistency` (`weight=0.005`, `warmup_steps=4000`, `ramp_steps=1000`).
3. **Stage 4 — RL Post-Training (`BimanualPanda` RoboEval / ALOHA):** Direct PPO or GRPO post-training (`bc_warm_start: false`) in MuJoCo on 16-DoF `BimanualPanda` RoboEval tasks (`lift_pot`, `lift_tray`, `pack_box`, `cube_handover`, `rotate_valve`) and ALOHA tasks (`hurdle_transfer`), scored by pluggable VLM reward judges.

All stages persist `loguru` logs to `<ckpt_dir>/train.log`, TensorBoard events to `tb/`, and animated epoch/rollout GIFs (`quadrant.gif`, `rollout_model_view.gif`, `world_model_action.gif`, `rollout_task.gif`, `attention_rollout.{gif,mp4}`).

---

## Quick Start

```bash
# Stage 1 — Pretrain
hale-wam-train --config configs/nimbus/pretrain_mix.yaml

# Stage 2 — Midtrain
hale-wam-train --config configs/nimbus/midtrain.yaml \
  --init_from outputs/experiments/nimbus_pretrain_mix/navik_vla_best.pt

# Stage 4 — Direct RL post-training (bc_warm_start: false)
hale-wam-vlm-ppo all --config configs/roboeval/ppo.yaml
```

### Loading a Model in Python

```python
import torch
from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.nn.models.navik_vla import NavikVLM

cfg = NavikVLMConfig(world_model_targets=("rgb", "depth"))
model = NavikVLM(cfg).eval()
```

---

## Intended Uses & Limitations

- **Intended uses:** Research on unified world-action VLAs, MeanFlow RGB+depth imagination, 3-D tri-plane lifting, and VLM-rewarded bimanual RL.
- **Limitations:** Active-development checkpoints are **not** certified for unsupervised real-world robot deployment without task-specific validation and hardware safety interlocks.

---

## License

MIT License — see [`LICENSE`](LICENSE). Third-party submodules and commercial-permissive datasets retain their respective licenses as documented in [`NOTICE.md`](NOTICE.md).
