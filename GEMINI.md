# GEMINI.md — Antigravity Workspace Spec for HALE-WAM

Enforce all behavioral, engineering, spec-driven, and project rules in `CLAUDE.md` on every task (Think Before Coding, Simplicity First, Surgical Changes, Goal-Driven Execution, Engineering Spec, Spec-Driven Development, and Blog post per topic).

## Mandatory Pre-Code & Documentation Rules (Antigravity + Claude Code)
1. **Spec-Driven Development**: Before implementing any non-trivial change, verify the 5 spec questions (What is it? Who is it for? What is it not? What does done look like? What features are required?). Ask if anything is ambiguous; state the brief spec and turn done criteria into verifiable tests first.
2. **Blog Post per Topic**: Every new feature, model change, or study gets a beginner-friendly post in `project-page/blog/` using the existing frozen theme (opening with **Why** and **What**, clear figures/animations with captions, and honest measured numbers/limits), linked from the index and PR.
3. **Strict `nn` / `simulation` / `rl` separation**:
   - `Halo_VLA.nn`: pure neural building blocks only (never imports `models`, `training`, `dual_system`, `simulation`, or `rl`).
   - `Halo_VLA.simulation`: all MuJoCo environments, tasks, scripted experts, IK, datagen, and `mujoco_menagerie` / `ext_pkgs/mujoco_menagerie` asset resolution (`MenagerieAssets`).
   - `Halo_VLA.rl`: strictly RL algorithms (`PPOTrainer`, `GRPOTrainer`, `AdvantageEstimator`), BC trainers, actor/critic/trunk policies, rollout buffers, normalization, and pluggable VLM reward judges (`bc_warm_start: false` by default).
   - `Halo_VLA.hub`: Hugging Face streaming dataset and multi-stage checkpoint/config publishers (`hale-wam-publish`).
4. **One class per file**, SOLID design, standalone self-contained YAML configs under `configs/` (no `inherits:`) with explicit Pydantic validation (`StrictModel`), `loguru` logging (trainable + non-trainable parameter summary on every run), and tests under `tests/`.
5. **Default Visualizations**: every training epoch (including pretraining) and evaluation run writes animated `quadrant.gif`, `rollout_model_view.gif`, and `rollout_task.gif` by default across recipes/modes (including depth world model visualizations when `depth` is enabled).
6. **Workspace Skill**: See `.agents/skills/hale-wam-dev/SKILL.md` (synced with `.claude/skills/hale-wam-dev/SKILL.md`).
