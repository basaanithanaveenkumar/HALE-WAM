---
name: hale-wam-dev
description: Set up, navigate and test HALE-WAM (World-Action VLA + TPVFormer tri-planes + MeanFlow DiT + Simulation + VLM-rewarded PPO/GRPO). Read CLAUDE.md and GEMINI.md on every task.
---

# HALE-WAM Development (Antigravity & Claude Code)

Follow `/CLAUDE.md` and `/GEMINI.md` strictly on every task:
- **Think Before Coding & Spec-Driven Development**: answer the 5 spec questions (What, Who, Not, Done criteria, Features) before writing non-trivial code; write/run tests first against the done criteria.
- **Simplicity First & Surgical Changes**: minimum code solving the task cleanly, touching only what is needed, with one class per file, strict `nn` / `simulation` / `rl` boundaries, standalone YAML configs under `configs/` (no `inherits:`) with Pydantic validation, `loguru` parameter summaries (`Total` / `Trainable` / `Non-trainable`), and animated per-epoch visualizations (`quadrant.gif`, `rollout_model_view.gif`, `rollout_task.gif`, including depth world model predictions).
- **Blog post per topic**: add/update a beginner-friendly post in `project-page/blog/` (opening with **Why** and **What**, visuals with captions, and honest numbers) using the frozen project-page theme.

## Project Page Theme Rule (Frozen)
- **Freeze the current warm light-red `project-page/` aesthetic and theme** (`project-page/style.css`, hero canvas, rounded card grid, interactive tabs). Only extend blogs, results tables/charts, references, and architecture animations without redesigning the CSS theme or layout.

## Precision & World Model Defaults
- `lean_trainer` supports `--precision auto|fp32|bf16|fp16` (`train.precision: auto` selects `bfloat16` on Apple Silicon MPS and bf16-capable CUDA GPUs after verified MPS convergence benchmarks).
- World model targets accept any non-empty subset of `rgb`, `depth`, `normal`, and `optical_flow` (RGB and normals may be omitted, e.g. `[depth, optical_flow]`), plus optional 6-DoF camera `ego_motion_enabled`, multi-hypothesis `num_depth_hypotheses`, and stochastic Flow-Matching SDE RL sampling (`flow.sde_enabled`, `flow.num_trajectories`).

## Quick Commands
- `make trace CONFIG=configs/master/pretrain.yaml`
- `make test` (`uv run --no-sync pytest tests/ai_generated -q -m "not slow"`)
- `uv run --no-sync hale-wam-profile --config configs/master/pretrain.yaml --inference-only`
- `uv run --no-sync tensorboard --logdir outputs/`
- `uv run --no-sync hale-wam-publish checkpoints --repo-id naveenkumarbasaanitha/hale-wam-tpvformer`
