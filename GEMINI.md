# GEMINI.md — Antigravity Workspace Spec for HALE-WAM

Follow all behavioral, engineering, spec-driven, and project rules in `CLAUDE.md`.

## Key Architecture Rules (Antigravity + Claude Code)
1. **Strict `nn` / `simulation` / `rl` separation**:
   - `Halo_VLA.nn`: pure neural building blocks only (never imports `models`, `training`, `dual_system`, `simulation`, or `rl`).
   - `Halo_VLA.simulation`: all MuJoCo environments, tasks, scripted experts, IK, datagen, and `mujoco_menagerie` / `ext_pkgs/mujoco_menagerie` asset resolution (`MenagerieAssets`).
   - `Halo_VLA.rl`: strictly RL algorithms (`PPOTrainer`, `GRPOTrainer`, `AdvantageEstimator`), BC trainers, actor/critic/trunk policies, rollout buffers, normalization, and pluggable VLM reward judges.
   - `Halo_VLA.hub`: Hugging Face streaming dataset and multi-stage checkpoint/config publishers (`hale-wam-publish`).
2. **One class per file**, SOLID design, YAML configs with explicit Pydantic validation (`StrictModel`), `loguru` logging (trainable + non-trainable parameter summary on every run), and tests under `tests/`.
3. **Default Visualizations**: every training epoch and evaluation run writes `quadrant.gif`, `rollout_model_view.gif`, and `rollout_task.gif` by default across recipes/modes.
4. **Workspace Skill**: See `.agents/skills/hale-wam-dev/SKILL.md` (synced with `.claude/skills/hale-wam-dev/SKILL.md`).
