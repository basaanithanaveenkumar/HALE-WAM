# AGENTS.md — HALE-WAM Agent Instructions

Read and enforce `GEMINI.md` and `CLAUDE.md` (Sections 1–11) on every task. Antigravity auto-loads `GEMINI.md` and `AGENTS.md` on every turn; `CLAUDE.md` is the full upstream spec.
Workspace skill reference: `.agents/skills/hale-wam-dev/SKILL.md` and `.claude/skills/hale-wam-dev/SKILL.md`.

## Non-Negotiable Gates
- **Approval Gate & 5-Question Spec:** Before non-trivial edits or regenerating visualizations, confirm What / Who / Not / Done / Features, state a brief plan, and wait for user approval. **Ask questions one by one — never group multiple questions into a single message.** Record a fixed-seed baseline before changing existing behavior.
- **3-Model Split & Subagent Assignment (Sections 10–11):** Use distinct models/sessions for Coding, stub-only Test (`scripts/extract_test_stubs.py`, no implementation bodies), and read-only Review. Stop and ask if unavailable.
  - **Implementation:** `Gemini Helium (Medium)`
  - **Test cases:** `Gemini Neon (Low)`
  - **Code review:** `Gemini Hydrogen (Medium)`
- **Branch & PR Workflow:** One branch and one PR per new task (`feat/<topic>`, `fix/<topic>`, `docs/<topic>`). Stay on the new branch after creating or merging its PR. Never push directly to `main` or merge a PR without explicit user approval.
- **Unified WebDataset Cache:** WebDataset (`data/webdataset/` shards + manifests) is the single cache for all stages. Embed DINOv2 / DA3 teacher targets once on shard conversion via `TeacherTargetAnnotator`; never create separate `dino_cache` or `da3_cache` directories.
- **Step-by-Step Readable Code:** One class per file, 1-to-1 `snake_case` mirrored tests (`tests/<pkg>/test_<module>.py`), `loguru` logging to `<ckpt_dir>/train.log`, shape comments in `forward()`, and one clear operation per line with concise inline comments:
  ```python
  g = self.gate(x)      # linear
  g = F.silu(g)         # activation: g * sigmoid(g)
  u = self.up(x)        # linear, no activation
  h = g * u             # gating: element-wise multiply
  return self.down(h)   # linear
  ```
- **HALE-WAM Architecture Defaults:** Keep `Navik_VLA` package name (`hale-wam-*` CLIs), LoRA-only adaptation with Muon optimizer, `BimanualPanda` + RoboEval / ALOHA simulation, `bc_warm_start: false`, and `dual_system`/`simulation`/`rl`/`hub` intact.
- **Registered, Config-Selected Metrics:** Every metric must be registered in `METRICS` and selected in the YAML config (console/`train.log` vs TensorBoard).
- **Default Visualizations:** Every epoch/checkpoint and RL run writes animated `quadrant.gif`, `rollout_model_view.gif`, `world_model_action.gif`, `rollout_task.gif`, and `attention_rollout.{gif,mp4}` on the dataset actually trained on.
- **Commercial Permissive Data & Library Licensing Policy:** Enforced via `configs/data/license_policy.yaml` and programmatic `LicensePolicy`/`LicenseFilter`. Allowed (`allowed_licenses`): `cc0`, `public-domain`, `0bsd`, `mit`, `apache-2.0`, `bsd-2-clause`, `bsd-3-clause`, `isc`, `unlicense`, `zlib`, `pddl`, plus `attribution_required` (`odc-by`, `cc-by-4.0`) recorded in `NOTICE.md`. Strictly forbidden in training mixes: `CC-BY-NC*`, `CC-BY-SA*`, `GPL*`, `AGPL*`, `LGPL*`, empty/unknown, or gated non-commercial terms. Dependencies must be `MIT`, `Apache-2.0`, `BSD-2/3-Clause`, `PSF-2.0`, or `ISC`.
- **README Style Guide:** Developer-first layout modeled on `ahmedtaha100/MoR` / Helion (Title & summary, Overview, ASCII Architecture, Features, Installation, Quick Start, Project Structure, Configuration table + Hyperparameters, Testing, References, License).
- **Blog Post per Topic:** Add a beginner-friendly post in `project-page/blog/` (Why, What, visuals, honest numbers/limits) for every new feature, model change, study, or experiment.
