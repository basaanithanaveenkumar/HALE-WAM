# HALE-WAM Engineering & Spec Rules (from `CLAUDE.md`)

Always follow `CLAUDE.md` at the repository root on every turn:

1. **Think Before Coding:** State assumptions explicitly. If multiple interpretations exist, present them instead of picking silently.
2. **Simplicity First:** Minimum code that solves the problem; no speculative features or unnecessary abstractions.
3. **Surgical Changes:** Touch only what the task requires. Clean up orphans your changes create.
4. **Goal-Driven Execution:** State verifiable checks (tests, config validation, real runs) and loop until they pass.
5. **Engineering Spec:**
   - Production code, SOLID & OOP, **one class per file**, modular importable package.
   - Layering: `nn` never imports `models`, `training`, `dual_system`, `simulation`, or `rl`.
   - `rl` contains only RL algorithms/policies/rewards/pipelines and imports environments from `Navik_VLA.simulation`.
   - Use `loguru` for logging, YAML configs with inheritance (`configs/`), registries for swappable components, **MIT / Apache-2.0 libraries only**.
   - Clear docstrings and step-by-step `forward` with a shape comment on every line.
   - **Never push to `main`** unless explicitly asked.
6. **Spec-Driven Development:** Before non-trivial work, confirm the 5 spec questions (What is it? Who is it for? What is it not? What does done look like? What features?). Ask if anything is missing; write a short spec before coding.
7. **Blog Post per Topic:** Every new topic/feature/model change gets a beginner-friendly post under `docs/blog/` (opening with **Why** and **What** with real numbers, diagrams/visuals, honest limits) linked from `docs/blog/README.md`.
8. **Offline Data Pipelines:** Never run heavy teacher models (DA3, DINOv2, GeoCalib) inside the training step loop; precompute targets offline into disk caches and release VRAM before training.
9. **Approval Gate:** Present the spec/plan and get explicit user approval before implementing non-trivial changes or regenerating visualizations.
10. **Dataset-Native Visualizations:** Epoch visualizations (`rollout_model_view.gif`) and full-episode 2×3 `attention_rollout.{gif,mp4}` MUST run on the **dataset actually trained on** (not an unrelated simulator).
11. **Persist `loguru` Logs:** Save all `loguru` training logs to `<ckpt_dir>/train.log` on every training run.
12. **Unified WebDataset Cache:** WebDataset (`data/webdataset/` shards + manifests) is the single cache across all training and validation stages; embed frozen teacher targets (DINOv2, DA3 depth/normals) once during shard conversion via `TeacherTargetAnnotator` and reuse valid shards via fingerprints/manifests.
13. **Clean TensorBoard Logging (`Holo-Plane-JEPA` style):** Never log `param_norm/*` or `param_std/*` scalars to TensorBoard; log `config/resolved_yaml` plus clean scalars, images, and optional histograms.
