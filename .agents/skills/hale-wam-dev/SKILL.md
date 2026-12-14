---
name: hale-wam-dev
description: Set up, navigate and test HALE-WAM (World-Action VLA + TPVFormer tri-planes + MeanFlow DiT + Simulation + VLM-rewarded PPO/GRPO). Read CLAUDE.md and GEMINI.md on every task.
---

# HALE-WAM Development (Antigravity & Claude Code)

Follow `/CLAUDE.md` and `/GEMINI.md` strictly: one class per file, strict `nn` / `simulation` / `rl` boundaries, YAML configs with Pydantic validation, `loguru` parameter summaries (`Total` / `Trainable` / `Non-trainable`), and per-epoch visualizations (`quadrant.gif`, `rollout_model_view.gif`, `rollout_task.gif`).

## Quick Commands
- `make trace CONFIG=configs/master/pretrain.yaml`
- `make test` (`uv run --no-sync pytest tests/ai_generated -q -m "not slow"`)
- `uv run --no-sync hale-wam-profile --config configs/master/pretrain.yaml --inference-only`
- `uv run --no-sync tensorboard --logdir outputs/`
- `uv run --no-sync hale-wam-publish checkpoints --repo-id naveenkumarbasaanitha/hale-wam-tpvformer`
