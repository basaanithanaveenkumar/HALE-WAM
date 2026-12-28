---
name: hale-wam-dev
description: Set up, navigate and test HALE-WAM (World-Action VLA + TPVFormer tri-planes + MeanFlow DiT + Simulation + VLM-rewarded PPO/GRPO). Read CLAUDE.md and GEMINI.md on every task.
---

# HALE-WAM Development (Antigravity & Claude Code)

Follow `/CLAUDE.md` and `/GEMINI.md` strictly on every task:
- **Think Before Coding & Spec-Driven Development**: answer the 5 spec questions (What, Who, Not, Done criteria, Features) before writing non-trivial code; write/run tests first against the done criteria.
- **Simplicity First & Surgical Changes**: minimum code solving the task cleanly, touching only what is needed, with one class per file, strict `nn` / `simulation` / `rl` boundaries, standalone YAML configs under `configs/` (no `inherits:`) with Pydantic validation, `loguru` parameter summaries (`Total` / `Trainable` / `Non-trainable`), and animated per-epoch visualizations (`quadrant.gif`, `rollout_model_view.gif`, `rollout_task.gif`, including depth world model predictions).
- **Blog post per topic**: add/update a beginner-friendly post in `project-page/blog/` (opening with **Why** and **What**, visuals with captions, and honest numbers) using the frozen project-page theme.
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

## Project Page Theme Rule (Frozen)
- **Freeze the current warm light-red `project-page/` aesthetic and theme** (`project-page/style.css`, hero canvas, rounded card grid, interactive tabs). Only extend blogs, results tables/charts, references, and architecture animations without redesigning the CSS theme or layout.

## Precision & World Model Defaults
- `lean_trainer` supports `--precision auto|fp32|bf16|fp16` (`train.precision: auto` selects `bfloat16` on Apple Silicon MPS and bf16-capable CUDA GPUs after verified MPS convergence benchmarks).
- World model targets accept any non-empty subset of `rgb`, `depth`, `normal`, and `optical_flow` (RGB and normals may be omitted, e.g. `[depth, optical_flow]`), plus optional 6-DoF camera `ego_motion_enabled`, multi-hypothesis `num_depth_hypotheses`, and stochastic Flow-Matching SDE RL sampling (`flow.sde_enabled`, `flow.num_trajectories`).

## Quick Commands
- `make trace CONFIG=configs/nimbus/pretrain.yaml`
- `make test` (`uv run --no-sync pytest tests/ai_generated -q -m "not slow"`)
- `uv run --no-sync hale-wam-profile --config configs/nimbus/pretrain.yaml --inference-only`
- `uv run --no-sync tensorboard --logdir outputs/`
- `uv run --no-sync hale-wam-publish checkpoints --repo-id naveenkumarbasaanitha/hale-wam-tpvformer`
