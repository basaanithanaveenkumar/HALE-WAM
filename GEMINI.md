# GEMINI.md — Antigravity Always-On Spec for HALE-WAM

Antigravity only auto-loads `GEMINI.md` and `AGENTS.md` (capped at `24 KB` each) and does NOT auto-load `CLAUDE.md`. This file mirrors every mandatory gate from `CLAUDE.md` Sections 1–11 so every Antigravity turn enforces them by default. The project/CLI suite is **HALE-WAM** (`hale-wam-*`); the Python package remains `Navik_VLA` (`src/Navik_VLA/`).

## 1. Behavioral Guidelines (Sections 1–4)
1. **Think Before Coding:** State assumptions explicitly. If multiple interpretations exist, present them — never pick silently. Say when a simpler approach exists. Stop and ask when anything is unclear. **Ask questions one by one — never group multiple questions into a single message.**
2. **Simplicity First:** Minimum code solving the task. No speculative features, unnecessary abstractions, or dead fallbacks.
3. **Surgical Changes:** Touch only what the task requires. Match existing style. Remove orphans created by your own edits; mention unrelated dead code without deleting it.
4. **Goal-Driven Execution:** Turn tasks into verifiable criteria (`[Step] -> verify: [check]`). Loop until verified.

## 2. Hard Pre-Code Gates
1. **Spec-Driven Development + Approval Gate:** Before ANY non-trivial change (feature, module, pipeline, refactor, or visualization regeneration), verify the 5 spec questions: (1) What is it? (2) Who is it for? (3) What is it not? (4) What does done look like? (5) What features are required? If any is missing/ambiguous, stop and ask **one question at a time** (wait for the user's answer before asking the next). State the brief spec + plan and get explicit user approval before editing code or regenerating visualizations.
2. **Pre-Change Reference Baseline (Section 8):** Before modifying existing behavior/code, record fixed-seed reference inputs, weights, outputs, losses, and metrics so regressions are verifiable.
3. **Commercial Permissive Data & Library Licensing Policy:**
   - **Policy config:** Enforced via `configs/data/license_policy.yaml` and programmatic `LicensePolicy` / `LicenseFilter`.
   - **Allowed (zero-restriction):** `cc0`, `public-domain`, `0bsd`, `mit`, `apache-2.0`, `bsd-2-clause`, `bsd-3-clause`, `isc`, `unlicense`, `zlib`, `pddl`.
   - **Allowed with attribution tracking (`attribution_required`):** `odc-by` and `cc-by-4.0` only when explicitly recorded in `NOTICE.md`.
   - **Strictly forbidden in training mixes:** `CC-BY-NC*`, `CC-BY-SA*`, `GPL*`, `AGPL*`, `LGPL*`, empty/unknown licenses, and gated non-commercial terms. Use `arete-robotics/egocentric-10k-actions-sample` (Apache-2.0), `RoboCOIN/*` (Apache-2.0), `cadene/droid_1.0.1` (Apache-2.0), `HuggingFaceVLA/libero` (Apache-2.0) — never `arete-robotics/egocentric-10k-actions` or `airoa-org/airoa-moma`.
   - **Third-party Python libraries:** `MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `PSF-2.0`, or `ISC` only. Copyleft (`GPL*`, `AGPL*`, `SSPL*`) is forbidden.

## 3. Architecture, Style & Naming (Sections 5–7)
- **Strict Layer Separation:**
  - `nn/layers` never imports `nn/blocks` or `nn/models`; `nn/blocks` never imports `nn/models`; `nn` / `losses` / `metrics` never import `training`, `dual_system`, `simulation`, or `rl`.
  - `Navik_VLA.simulation`: all MuJoCo environments, tasks, scripted experts, IK, datagen, `BimanualPanda` + RoboEval / ALOHA tasks, and `MenagerieAssets`.
  - `Navik_VLA.rl`: strictly RL algorithms (`PPOTrainer`, `GRPOTrainer`, `AdvantageEstimator`), BC trainers, actor/critic/trunk policies, rollout buffers, normalization, and VLM reward judges (`bc_warm_start: false` by default).
  - `Navik_VLA.hub`: Hugging Face dataset and checkpoint/config publishers (`hale-wam-publish`).
  - Keep `dual_system`, `simulation`, `rl`, and `hub` intact through refactoring and Section 9 migration.
- **Training Defaults:** LoRA-only VLM adaptation paired with the Muon optimizer (`match_rms_adamw`), EMA weights, and BF16 precision.
- **Modularity:** One class per file, SOLID/OOP, target `<200` lines/file and `<40` lines/function, no circular imports.
- **1-to-1 Naming & Mirrored Tests:** Lowercase `snake_case` (1–4 words) matching the single class (`OptimizerFactory` -> `optimizer_factory.py`). No parent-folder stuttering, no `_and_`/`_fixes`/`_patch`/`_temp`/`utils`/`helpers`/`common`/`v2`. Mirror tests 1-to-1: `src/Navik_VLA/<pkg>/<module>.py` -> `tests/<pkg>/test_<module>.py`.
- **Step-by-Step Readable Code:** One clear operation per line with concise inline comments explaining each step; shape comments on every tensor line inside `forward()`; type hints and docstrings on all public classes and functions:
  ```python
  g = self.gate(x)      # linear
  g = F.silu(g)         # activation: g * sigmoid(g)
  u = self.up(x)        # linear, no activation
  h = g * u             # gating: element-wise multiply
  return self.down(h)   # linear
  ```
- **Registries & Config-Selected Metrics:** Register every layer, block, model, loss, metric, dataset, loader, preprocessor, generator, visualizer, optimizer, and schedule (`LAYERS`, `BLOCKS`, `MODELS`, `LOSSES`, `METRICS`, `DATASETS`, `LOADERS`, `PROCESSORS`, `GENERATORS`, `VISUALIZERS`, `OPTIMIZERS`, `SCHEDULES`). Every metric must be registered in `METRICS` and selected in YAML config (console/`train.log` vs TensorBoard).
- **Logging & Exceptions:** Use `loguru` (never `print` or stdlib `logging`). Persist training logs to `<ckpt_dir>/train.log` (or `<output_root>/<recipe_name>/<stage>/train.log` once Section 9 recipes exist). Raise specific exceptions with actionable messages (never warn and continue).

## 4. Caching, Visualizations, Docs & Workflow
- **Unified WebDataset Cache (Single Cache):** WebDataset (`data/webdataset/` shards + manifests) is the **only** cache across all training and validation stages. Compute frozen teacher targets (DINOv2 patch tokens, DA3 depth/normals/residuals) once during shard conversion via `TeacherTargetAnnotator` so teachers use 0 MB VRAM during training. Never create separate DINO or DA3 disk caches; reuse valid shards via fingerprints/manifests.
- **Default Visualizations:** Every training epoch (including pretraining), evaluation, and RL run writes animated `quadrant.gif`, `rollout_model_view.gif`, `world_model_action.gif`, `rollout_task.gif`, and `attention_rollout.{gif,mp4}` by default on the **dataset actually trained on** (including depth visualizations when `depth` is enabled).
- **Blog Post per Topic:** Every new feature, model change, study, or experiment gets a beginner-friendly post in `project-page/blog/` using the existing frozen theme (opening with **Why** and **What** with real measured numbers, figures/animations with captions, honest limits), linked from `project-page/blog/index.html` and the PR. (Behaviour-preserving refactors do not need a post.)
- **README Style Guide:** Developer-first layout modeled on `ahmedtaha100/MoR` / Helion: (1) Title & summary, (2) Overview, (3) ASCII Architecture (`┌─┐ │ └─┘`), (4) Features, (5) Installation, (6) Quick Start, (7) Annotated Project Structure, (8) Configuration table + Key Hyperparameters, (9) Testing, (10) References & License.
- **Two-Phase Configs:** Standalone self-contained `StrictModel` YAML configs (no `inherits:`) remain active until Sections 1–8 pass and a Section 9 prototype recipe is approved; afterwards use `configs/recipes/` (`base:` / `overrides:`) and Section 9.3 sequential model definitions (`stack` / `loop` / `operation_order` / `input_injection`).
- **Branch & PR Workflow:** One branch and one PR per new task (`feat/<topic>`, `fix/<topic>`, `docs/<topic>`). Stay on the new branch after creating or merging its PR. Never push directly to `main` or merge a PR without explicit user approval.

## 5. Independent 3-Model Testing, Review & Subagent Assignment (Sections 10–11)
For every non-trivial change (as defined under Spec-Driven Development):
- **Subagent Model Assignment:**
  - **Implementation:** `Gemini Helium (Medium)`
  - **Test cases:** `Gemini Neon (Low)`
  - **Code review:** `Gemini Hydrogen (Medium)`
- **3 Distinct Models / Sessions:**
  1. **Coding Agent** implements the approved spec.
  2. **Test Agent** (different model, fresh session) sees **only** the task prompt, approved spec, config schemas, paper references, and AST stubs generated by `scripts/extract_test_stubs.py` (NO function/class bodies, NO coding-agent chat/plans). It writes 1-to-1 mirrored tests covering normal, edge, invalid-input, numerical-tolerance, gradient, determinism, and checkpoint round-trip cases.
  3. **Review Agent** (3rd distinct model, fresh read-only session) inspects code, diff, tests, and configs; checks correctness, behavior changes, data leakage, checkpoint/WebDataset compatibility, test strength, design, and readability; reports `blocker` / `major` / `minor` findings with file/line/evidence/rule; never edits code or tests.
- If separate models/agents are unavailable, **stop and tell the user**; the coding agent writes tests only if explicitly approved for that task.
- A separate runner (or parent session if subagent shell permissions are blocked) executes `pytest` against read-only test files. Record the model used for each role, exact test output, and open minor findings. No merge/completion with any open `blocker` or `major` finding.
- Workspace skill reference: `.agents/skills/hale-wam-dev/SKILL.md` (synced with `.claude/skills/hale-wam-dev/SKILL.md`).
