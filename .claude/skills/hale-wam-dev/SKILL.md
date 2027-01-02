---
name: hale-wam-dev
description: Set up, navigate and smoke-test HALE-WAM (the Navik-VLA world-action model — VLA + flow-matching actions + DiT future-frame prediction). Use when starting work in this repo, when imports fail, when locating a component, or before editing src/Navik_VLA/nn or src/Navik_VLA/models.
---

# HALE-WAM development

HALE-WAM extends the Hale-VLA design with a **flow-matching action decoder** and a
**DiT world model** that predicts future RGB frames. The model class is `NavikVLM`
(`src/Navik_VLA/models/navik_vla/navik_vlm.py`), configured by `NavikVLMConfig`
(`config/model_config.py`).

**Working rules:** follow `/CLAUDE.md` and `/GEMINI.md` on every task (Spec-Driven Development 5-question check, Simplicity First, Surgical Changes, Goal-Driven Execution, standalone YAML configs without `inherits:`, one class per file, and Blog post per topic on `project-page/blog/`).
- **Step-by-Step Readable Code**: write code one clear operation per line with concise inline comments explaining each step:
  ```python
  g = self.gate(x)      # linear
  g = F.silu(g)         # activation: g * sigmoid(g)
  u = self.up(x)        # linear, no activation
  h = g * u             # gating: element-wise multiply
  return self.down(h)   # linear
  ```
- **Registered, Config-Selected Metrics**: every metric must be registered in `METRICS` and selected in the YAML config, explicitly specifying which metrics are logged (console / `train.log`) and which are logged to TensorBoard.
- **Commercial-Use Only Licenses & Data**: use ONLY permissively licensed code, pretrained weights, and datasets that allow unrestricted commercial use with no caveats (**MIT, Apache-2.0, BSD, CC0**). Never use or default to non-commercial (`CC BY-NC`, `CC BY-NC-SA`), copyleft (`GPL`/`AGPL`), or custom/gated commercial-restricted datasets or weights (e.g., use `arete-robotics/egocentric-10k-actions-sample` Apache-2.0, `RoboCOIN/*` Apache-2.0, `cadene/droid_1.0.1` Apache-2.0, `HuggingFaceVLA/libero` Apache-2.0 — never `arete-robotics/egocentric-10k-actions` or `airoa-org/airoa-moma`).

## Environment

```bash
uv venv && source .venv/bin/activate
uv pip install -e '.[dev]'
```

## Code map (`src/Navik_VLA/`)

| Path | What it is |
|---|---|
| `nn/attention`, `nn/blocks`, `nn/moe`, `nn/positional` | attention, `TransformerBlock` / `DiTBlock`, `DeepseekMoE` + routers, RoPE (default) and time embeddings |
| `nn/mot` | Mixture of Transformers decoder (`use_mot`, off by default) |
| `nn/vita`, `models/vita` | VITA flow matching on a toy task (`hale-wam-vita-toy`); `docs/vita_wam_walkthrough.md` |
| `nn/backbones`, `nn/projectors`, `nn/heads` | decoder / ViT / DiT, vision connectors, LM / state / flow-action heads |
| `models/navik_vla/` | `NavikVLM.forward` -> `(logits, action_hiddens, visual_context_emb, world_video_query_hiddens)`; `compute_flow_loss`, `sample_actions`, `compute_visual_prediction_loss`, `predict_visual_future` |
| `models/visual_prediction/` | `RGBFramePredictor` (alias `VisualDiTPredictor`): world-action tokens, cross-attention, CFG, MeanFlow (`mean_flow.py`), VGG + SSIM + temporal losses |
| `config/` | `NavikVLMConfig`, YAML run-config schema, `special_tokens.json` (cosmo2, 49,152 + 4) |
| `dataloader/` | EO-Data1.5M, AIRoA MoMa (local clone), DROID (LeRobot format), stage mixtures |
| `data_gen/` | depth/normal labels for the world model: teachers (`da3` default, `moge2`), tiling, normals from depth, `hale-wam-teacher-benchmark` (`docs/geometry_targets.md`) |
| `data_gen/sim_replay/` | rebuild generated episodes with all cameras, exact depth, camera poses and gravity offsets: `hale-wam-sim-replay` (`docs/depth_action_consistency.md`) |
| `models/kinematics/`, `models/consistency/` | differentiable forward kinematics and camera rigs; the depth-action consistency loss (moving and static camera rules), `hale-wam-consistency-dry-run` |
| `inference/rollout/` | closed-loop evaluation: `SimBackend` registry (ALOHA, G1), `ChunkPolicy`, `hale-wam-rollout` (`docs/behaviour_cloning.md`) |
| `simulation/` | MuJoCo bimanual ALOHA & G1 environments, scripted experts, IK, tasks, and `MenagerieAssets` (`mujoco_menagerie` / `ext_pkgs/mujoco_menagerie`) |
| `rl/` | RL algorithms (`PPOTrainer`, `GRPOTrainer`, `AdvantageEstimator`), BC trainers, actor/critic/trunk policies, and pluggable VLM reward judges (`hale-wam-vlm-ppo`, `hale-wam-bimanual`) |
| `hub/` | HF Hub dataset (`pretrain`/`midtrain`/`finetune`) & multi-stage checkpoint publishers (`hale-wam-publish`) |
| `action_tokens/` | RT-2-style action tokenizer and ground-truth token pipeline: `hale-wam-action-tokens` (`docs/action_tokens.md`) |
| `visualization/rollout/` | videos of successful episodes: `hale-wam-rollout-film` (`docs/rollout_videos.md`) |
| `utils/checkpoint_loader.py` | `CheckpointLoader`: use it instead of `torch.load` for training checkpoints |

**Rule:** `nn` never imports `models`, `training`, `dual_system`, `simulation`, or `rl`.
`training/lean_trainer.py` (`hale-wam-train`, DDP by default) does training; `docs/world_model.md` is the DiT reference.

## Smoke test (CPU, about 30 s)

```bash
python - <<'PY'
import torch
from Navik_VLA.config import NavikVLMConfig
from Navik_VLA.models.navik_vla import NavikVLM
c = NavikVLMConfig(); m = NavikVLM(c).eval()
ids = torch.tensor([[c.image_token_id, c.image_token_id, 1, 2, c.state_token_id, 3,
                     c.action_token_id, c.world_video_token_id]])
with torch.no_grad():
    logits, act_h, vis_ctx, wv_h = m(torch.randn(1, 2, 3, 224, 224), ids, torch.ones_like(ids), torch.randn(1, 1, 32))
    print(logits.shape, act_h.shape, vis_ctx.shape, wv_h.shape)  # [1,400,49156] [1,1,512] [1,512] [1,1,512]
    print(m.sample_actions(act_h).shape)                          # [1,1,16,7]
PY
```

The default config has 175.8M parameters (decoder 68.8M, DiT world model 43.0M, ViT 10.0M,
token embedding and LM head 25.2M each, flow head 3.0M).

## Gotchas

- `forward` does **not** return actions. Train with `compute_flow_loss(action_hiddens, ...)`
  and sample with `sample_actions(action_hiddens, num_steps)` (Euler, 24 steps by default).
- The ViT here is **dense** (`use_moe=False`); only the decoder uses MoE (6 routed + 2 shared, top-2).
- The DiT runs in **pixel space** at 224×224 with patch 8 (784 tokens), and frames are ImageNet-normalised like the inputs.
- The world model predicts **depth and normals by default** (`world_model.targets`); RGB-only configs say `targets: [rgb]`, and depth/normal targets need `data.droid.geometry_cache_dir`.
- `visual_context_emb` averages decoder hidden states at the image positions of all input frames.
- `--dataset` in `hale-wam-train` accepts `eo`, `moma` and `droid`.

## Project Page Theme Rule (Frozen)

- **Freeze the current warm light-red `project-page/` aesthetic and theme** (`project-page/style.css`, hero canvas, rounded card grid, interactive tabs). Only extend blogs, results tables/charts, references, and architecture animations without redesigning the CSS theme or layout.
- `lean_trainer` supports `--precision auto|fp32|bf16|fp16` (`train.precision: auto` selects `bfloat16` on Apple MPS & bf16-capable CUDA GPUs).
- World model targets accept any non-empty subset of `rgb`, `depth`, `normal`, and `optical_flow` (omitting RGB/normals cleanly), plus configurable `ego_motion_enabled`, multi-hypothesis `num_depth_hypotheses`, and Flow-Matching SDE RL sampling (`flow.sde_enabled`, `flow.num_trajectories`).

## Before committing

```bash
black --check . && ruff check .
```
