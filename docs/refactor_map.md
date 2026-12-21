# HALE-WAM Refactor Map

Generated before moving any source file per `CLAUDE.md` Section 1.

## 1. Approved Spec (5 Questions)

1. **What is it?** A behaviour-preserving, architecture-preserving refactor of `src/Halo_VLA/` into the modular, registry-driven package layout defined in `CLAUDE.md` (Sections 1–8 + Section 9.7 logging first; Section 9 config-driven nodes gated on prototype approval).
2. **Who is it for?** HALE-WAM developers and the automated Stage 1–4 training, evaluation, RL, and visualization pipelines.
3. **What is it not?** Not an architecture or hyperparameter change, not a silent bug fix, not a breaking change to CLI commands (`hale-wam-*`), YAML config schemas, checkpoint keys, or offline caches (`dino_cache`, `da3_cache`), and not a deletion of pre-existing dead code. No blog post is required for a behaviour-preserving refactor.
4. **What does done look like?** All 611 source files mapped and migrated via `git mv`; `nn/`, `losses/`, and `metrics/` contain strictly their 3 required subfolders; one class per file (<200 lines/file, <40 lines/fn); shape comments in `forward()`; all 12 registries wired; zero `print()` or stdlib `logging`; tests, gradient checks, `ruff`, baseline numerical checks, and `./scripts/run_nimbus_smoke.sh` overfit pass; independent Test Agent (Sec 10) & Review Agent (Sec 11) sign-off; PR opened for final approval.
5. **What features are required?** Incremental wave-by-wave `git mv` migration, unified `core/` registries/builder/config loader, Section 9.7 `logging_utils/` + `configs/logging/`, and full backwards compatibility for existing CLIs/configs/checkpoints/caches.

### Confirmed Workflow Decisions

- **A1 (Git):** Pre-refactor working tree committed to `main` (`525318a`, excluding `data/webdataset/`), pushed to `origin/main` and backup branch `backup/pre-refactor-2026-12-21`; refactoring on `refactor/production-spec-complete`.
- **A2 (Gradient check):** Pre-existing `test_gradient_flow.py` AdaLN-Zero warmup failure fixed explicitly in separate commit `cc74467` (2 warmup steps so `final_layer` opens on step 1 and `adaLN_modulation` opens on step 2).
- **A3 (Agents):** Isolated subagents with distinct models for Test Agent (Sec 10) and Review Agent (Sec 11) per package.
- **A4 (Scope & merge gate):** Complete Sections 1–8 + Section 9.7 logging, verify smoke overfit, open PR, and wait for user approval before merging and before Section 9 prototype.

## 2. Repository Profile & Data Flow

- **Framework:** PyTorch 2.x, Hugging Face `transformers`/`datasets`, `timm`, `halos-lift`, `hale-blocks`, `geocalib`, `mujoco`, `loguru`, `tensorboard`, `pydantic` (`StrictModel`).
- **Task type:** Compact World-Action VLA (language + flow-matching actions + MeanFlow RGB/depth/normal/optical-flow DiT world model + MuJoCo VLM-rewarded PPO/GRPO).
- **Python files inventoried:** 611
- **CLI entry points (21):** `hale-wam-train`, `hale-wam-bimanual`, `hale-wam-vlm-ppo`, `hale-wam-rollout`, `hale-wam-rollout-film`, `hale-wam-action-tokens`, `hale-wam-infer`, `hale-wam-dream`, `hale-wam-moma-episodes`, `hale-wam-profile`, `hale-wam-showcase`, `hale-wam-step-compare`, `hale-wam-step-study`, `hale-wam-teacher-benchmark`, `hale-wam-sim-replay`, `hale-wam-consistency-dry-run`, `hale-wam-geometry-study`, `hale-wam-meanflow-film`, `hale-wam-vita-toy`, `hale-wam-droid-compare`, `hale-wam-publish`.

```mermaid
flowchart LR
  D[data/ datasets, cache, camera] --> M[nn/models HaloVLM, VITA, MoT]
  C[core/ config, registries, prompts] --> M
  M --> L[losses/ objectives, regularizers, composite]
  M --> T[training/ Stage 1-3 trainer & ckpts]
  T --> RL[rl/ Stage 4 PPO/GRPO + VLM judge]
  SIM[simulation/ MuJoCo tasks & envs] --> RL
  T --> E[evaluation/ rollouts & probes]
  RL --> E
  E --> MET[metrics/ quality, diagnostics, performance]
  E --> V[visualization/ GIFs, MP4, TensorBoard]
  LOG[logging_utils/ loguru + TB] --> T
```

## 3. Target Package Layout

```text
src/Halo_VLA/
  core/            registries (12), builder, config, prompts, exceptions, device
  nn/
    layers/        attention, embeddings, positional, moe, mot, vita primitives
    blocks/        transformer/DiT blocks, heads, projectors, lifting, vita, mot
    models/        HaloVLM, VITA, MoT, backbones, vision encoders, omni, kinematics
  losses/
    objectives/    geometry, optical flow, temporal grad, vita, multi-scale losses
    regularizers/  residual penalty
    composite/     visual prediction composite loss
  metrics/
    quality/       action & geometry metrics
    diagnostics/   param count & training health
    performance/   latency, throughput, profiling
  data/            datasets, generation, camera, action_tokens
  training/        trainer, optimizers, schedules, checkpoints
  evaluation/      inference, rollouts, benchmarks
  visualization/   plots, films, TensorBoard renderers
  logging_utils/   loguru + TensorBoard setup & GPU monitor
  cli/             thin entry points (all 21 hale-wam-* commands)
  dual_system/     kept top-level package
  simulation/      kept top-level package
  rl/              kept top-level package
  hub/             kept top-level package
```

## 4. Migration Waves

1. Wave 1: `core/` + `logging_utils/` + `configs/logging/` (registries, builder, config, exceptions, prompts, device, loguru/TB setup)
2. Wave 2: `losses/` (`objectives/`, `regularizers/`, `composite/`)
3. Wave 3: `metrics/` (`quality/`, `diagnostics/`, `performance/`)
4. Wave 4: `nn/layers/`
5. Wave 5: `nn/blocks/`
6. Wave 6: `nn/models/`
7. Wave 7: `data/` (`datasets/`, `generation/`, `camera/`, `action_tokens/`)
8. Wave 8: `evaluation/`
9. Wave 9: `training/`
10. Wave 10: `visualization/` (including splitting `epoch_visualizer.py` and `depth_action_tensorboard.py`)
11. Wave 11: `dual_system/`, `simulation/`, `rl/`, `hub/` (splits & style)
12. Wave 12: `cli/`, `README.md`, full lint/test/gradient/baseline/smoke-overfit verification & PR

## 5. Splits Plan (>200 lines or >1 class)

Total files flagged for splitting: **52**

| Old path | Lines | Reason |
|---|---:|---|
| `visualization/epoch_visualizer.py` | 1633 | 1633 lines (>200) |
| `dataloader/hf_streaming/egocentric_dataset.py` | 1119 | 1119 lines (>200) |
| `models/visual_prediction/rgb_frame_predictor.py` | 1083 | 1083 lines (>200) |
| `models/halo_vla/halo_vlm.py` | 795 | 795 lines (>200) |
| `dataloader/simulation_bc_dataset.py` | 633 | 633 lines (>200); 3 classes: _SimCameraTrack, _SimEpisode, SimulationBCDataset |
| `visualization/depth_action_tensorboard.py` | 586 | 586 lines (>200) |
| `training/lean_trainer.py` | 563 | 563 lines (>200) |
| `dataloader/eo_dataset/eo_dataset.py` | 525 | 525 lines (>200) |
| `dataloader/droid_dataset/droid_dataset.py` | 478 | 478 lines (>200) |
| `training/train_arg_parser.py` | 434 | 434 lines (>200) |
| `training/train_dataloaders.py` | 414 | 414 lines (>200) |
| `visualization/attention_rollout_video.py` | 398 | 398 lines (>200) |
| `config/model_config.py` | 385 | 385 lines (>200) |
| `models/visual_prediction/mean_flow.py` | 382 | 382 lines (>200) |
| `rl/pipelines/vlm_ppo_pipeline.py` | 378 | 378 lines (>200) |
| `utils/gpu_utilization_monitor.py` | 364 | 364 lines (>200); 2 classes: _PhaseAccumulator, GpuUtilizationMonitor |
| `training/optimizers/muon_aux_adamw.py` | 349 | 349 lines (>200) |
| `visualization/rollout/world_model_action_film.py` | 341 | 341 lines (>200) |
| `models/omni/native_vlm_decoder.py` | 337 | 337 lines (>200) |
| `dataloader/hf_streaming/airbot_mmk2_dataset.py` | 332 | 332 lines (>200) |
| `dataloader/airoa_moma_dataset/airoa_moma_dataset.py` | 311 | 311 lines (>200) |
| `visualization/rollout/lerobot_action_plot.py` | 297 | 297 lines (>200) |
| `dataloader/hf_streaming/hf_streaming_dataset.py` | 277 | 277 lines (>200) |
| `rl/vlm_reward/judged_rollout_pool.py` | 275 | 275 lines (>200) |
| `dataloader/hf_streaming/libero_dataset.py` | 268 | 268 lines (>200) |
| `visualization/showcase/quadrant_film.py` | 268 | 268 lines (>200) |
| `training/epoch_runner.py` | 267 | 267 lines (>200); 2 classes: EpochRunnerConfig, EpochRunner |
| `rl/policy/hale_trunk.py` | 262 | 262 lines (>200) |
| `data_gen/streaming_builder.py` | 259 | 259 lines (>200) |
| `utils/smoke_run_summary.py` | 256 | 256 lines (>200); 2 classes: StageMetricSummary, SmokeRunSummary |
| `models/halo_vla/flow_action_head_mixin.py` | 252 | 252 lines (>200) |
| `visualization/showcase/architecture_episode_builder.py` | 250 | 250 lines (>200) |
| `training/training_logger.py` | 246 | 246 lines (>200) |
| `nn/backbones/dit.py` | 245 | 245 lines (>200) |
| `dataloader/eo_dataset/common.py` | 243 | 243 lines (>200) |
| `utils/lora_checkpoint.py` | 242 | 242 lines (>200) |
| `visualization/tpv_feature_analyzer.py` | 239 | 239 lines (>200) |
| `nn/lifting/spatial_lifter.py` | 237 | 237 lines (>200) |
| `visualization/rollout/model_view_film.py` | 233 | 233 lines (>200) |
| `models/halo_vla/visual_prediction_mixin.py` | 231 | 231 lines (>200) |
| `models/consistency/depth_action_consistency.py` | 228 | 228 lines (>200) |
| `data_gen/sim_replay/sim_replay_pipeline.py` | 222 | 222 lines (>200) |
| `data_gen/geometry/da3_depth_cache.py` | 218 | 218 lines (>200) |
| `models/visual_prediction/dino_target_cache.py` | 217 | 217 lines (>200) |
| `device.py` | 211 | 211 lines (>200) |
| `dataloader/airoa_moma_dataset/moma_episode_index.py` | 207 | 207 lines (>200) |
| `visualization/showcase/frame_sampler.py` | 207 | 207 lines (>200) |
| `utils/warm_start_loader.py` | 206 | 206 lines (>200) |
| `training/training_step/halo_vla_training_step.py` | 204 | 204 lines (>200) |
| `training/optimizers/optimizer_factory.py` | 203 | 203 lines (>200) |
| `dataloader/droid_dataset/droid_episode_index.py` | 202 | 202 lines (>200) |
| `simulation/tasks/sim_task_suite.py` | 139 | 2 classes: SimTaskSpec, SimTaskSuite |

## 6. Complete File & Class Refactor Map (All 611 Files)

### `(root)` (2 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `__init__.py` | 90 | _OptionalKernelFallbackFilter | `__init__.py` | Keep; lightweight re-exports |
| `device.py` | 211 | DeviceError | `core/device.py` | Move; replace stdlib logging with loguru |

### `action_tokens` (6 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `action_tokens/__init__.py` | 18 | — | `data/action_tokens/__init__.py` | Move |
| `action_tokens/action_token_pipeline.py` | 86 | ActionTokenPipeline | `data/action_tokens/action_token_pipeline.py` | Move |
| `action_tokens/action_token_vocab.py` | 72 | ActionTokenVocab | `data/action_tokens/action_token_vocab.py` | Move |
| `action_tokens/action_tokenizer.py` | 103 | ActionTokenizer | `data/action_tokens/action_tokenizer.py` | Move |
| `action_tokens/lerobot_episode_reader.py` | 39 | LeRobotEpisodeReader | `data/action_tokens/lerobot_episode_reader.py` | Move |
| `action_tokens/round_trip_report.py` | 66 | RoundTripReport | `data/action_tokens/round_trip_report.py` | Move |

### `benchmark` (11 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `benchmark/__init__.py` | 19 | — | `evaluation/benchmark/__init__.py` | Move |
| `benchmark/droid_episode.py` | 51 | DroidEpisode | `evaluation/benchmark/droid_episode.py` | Move |
| `benchmark/episode_features.py` | 37 | EpisodeFeatures | `evaluation/benchmark/episode_features.py` | Move |
| `benchmark/episode_scorer.py` | 118 | EpisodeScorer | `evaluation/benchmark/episode_scorer.py` | Move |
| `benchmark/feature_extractor.py` | 78 | FeatureExtractor | `evaluation/benchmark/feature_extractor.py` | Move |
| `benchmark/head_comparison.py` | 145 | HeadComparison | `evaluation/benchmark/head_comparison.py` | Move |
| `benchmark/head_controls.py` | 125 | HeadControls | `evaluation/benchmark/head_controls.py` | Move |
| `benchmark/latency_meter.py` | 63 | LatencyMeter | `metrics/performance/latency_meter.py` | Move to metrics/performance/ |
| `benchmark/latency_stats.py` | 15 | LatencyStats | `metrics/performance/latency_stats.py` | Move to metrics/performance/ |
| `benchmark/model_timer.py` | 96 | ModelTimer | `metrics/performance/model_timer.py` | Move to metrics/performance/ |
| `benchmark/speed_comparison.py` | 59 | SpeedComparison | `metrics/performance/speed_comparison.py` | Move to metrics/performance/ |

### `camera` (7 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `camera/__init__.py` | 17 | — | `data/camera/__init__.py` | Move |
| `camera/camera_calibration.py` | 35 | CameraCalibration | `data/camera/camera_calibration.py` | Move |
| `camera/colmap_ego_motion.py` | 91 | ColmapEgoMotion | `data/camera/colmap_ego_motion.py` | Move |
| `camera/geocalib_estimator.py` | 123 | GeoCalibEstimator | `data/camera/geocalib_estimator.py` | Move |
| `camera/gravity_aligned_frame.py` | 34 | GravityAlignedFrame | `data/camera/gravity_aligned_frame.py` | Move |
| `camera/session_calibration_cache.py` | 178 | SessionCalibrationCache | `data/camera/session_calibration_cache.py` | Move |
| `camera/simulator_calibration.py` | 35 | SimulatorCalibration | `data/camera/simulator_calibration.py` | Move |

### `cli` (23 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `cli/__init__.py` | 1 | — | `cli/__init__.py` | Keep package (split >200-line / multi-class files) |
| `cli/action_tokens.py` | 31 | — | `cli/action_tokens.py` | Keep package (split >200-line / multi-class files) |
| `cli/bimanual.py` | 142 | — | `cli/bimanual.py` | Keep package (split >200-line / multi-class files) |
| `cli/consistency_dry_run.py` | 47 | — | `cli/consistency_dry_run.py` | Keep package (split >200-line / multi-class files) |
| `cli/dream.py` | 42 | — | `cli/dream.py` | Keep package (split >200-line / multi-class files) |
| `cli/droid_compare.py` | 88 | — | `cli/droid_compare.py` | Keep package (split >200-line / multi-class files) |
| `cli/geometry_study.py` | 119 | — | `cli/geometry_study.py` | Keep package (split >200-line / multi-class files) |
| `cli/inference.py` | 48 | — | `cli/inference.py` | Keep package (split >200-line / multi-class files) |
| `cli/meanflow_film.py` | 50 | — | `cli/meanflow_film.py` | Keep package (split >200-line / multi-class files) |
| `cli/moma_episodes.py` | 44 | — | `cli/moma_episodes.py` | Keep package (split >200-line / multi-class files) |
| `cli/profile.py` | 41 | — | `cli/profile.py` | Keep package (split >200-line / multi-class files) |
| `cli/publish.py` | 54 | — | `cli/publish.py` | Keep package (split >200-line / multi-class files) |
| `cli/rl_mujoco.py` | 86 | — | `cli/rl_mujoco.py` | Keep package (split >200-line / multi-class files) |
| `cli/rollout.py` | 68 | — | `cli/rollout.py` | Keep package (split >200-line / multi-class files) |
| `cli/rollout_film.py` | 82 | — | `cli/rollout_film.py` | Keep package (split >200-line / multi-class files) |
| `cli/showcase.py` | 147 | — | `cli/showcase.py` | Keep package (split >200-line / multi-class files) |
| `cli/sim_replay.py` | 49 | — | `cli/sim_replay.py` | Keep package (split >200-line / multi-class files) |
| `cli/step_compare.py` | 86 | — | `cli/step_compare.py` | Keep package (split >200-line / multi-class files) |
| `cli/step_study.py` | 84 | — | `cli/step_study.py` | Keep package (split >200-line / multi-class files) |
| `cli/teacher_benchmark.py` | 69 | — | `cli/teacher_benchmark.py` | Keep package (split >200-line / multi-class files) |
| `cli/train.py` | 44 | — | `cli/train.py` | Keep package (split >200-line / multi-class files) |
| `cli/vita_toy.py` | 87 | — | `cli/vita_toy.py` | Keep package (split >200-line / multi-class files) |
| `cli/vlm_ppo.py` | 98 | — | `cli/vlm_ppo.py` | Keep package (split >200-line / multi-class files) |

### `config` (51 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `config/__init__.py` | 23 | — | `core/config/__init__.py` | Move; preserve StrictModel YAML schemas |
| `config/model_config.py` | 385 | HaloVLMConfig | `core/config/model_config.py` | Move; preserve StrictModel YAML schemas |
| `config/overrides.py` | 100 | — | `core/config/overrides.py` | Move; preserve StrictModel YAML schemas |
| `config/run_config.py` | 120 | VLARunConfig | `core/config/run_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/__init__.py` | 36 | — | `core/config/sections/__init__.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/base.py` | 57 | VLASection | `core/config/sections/base.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/benchmark/__init__.py` | 6 | — | `core/config/sections/benchmark/__init__.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/benchmark/compared_run.py` | 13 | ComparedRun | `core/config/sections/benchmark/compared_run.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/benchmark/droid_compare_config.py` | 31 | DroidCompareConfig | `core/config/sections/benchmark/droid_compare_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/data/__init__.py` | 19 | — | `core/config/sections/data/__init__.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/data/camera_data_config.py` | 23 | CameraDataConfig | `core/config/sections/data/camera_data_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/data/droid_config.py` | 26 | DroidConfig | `core/config/sections/data/droid_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/data/hf_stream_config.py` | 27 | HFStreamConfig | `core/config/sections/data/hf_stream_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/data/language_config.py` | 25 | LanguageConfig | `core/config/sections/data/language_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/data/moma_config.py` | 22 | MomaConfig | `core/config/sections/data/moma_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/data/vla_data_config.py` | 96 | VLADataConfig | `core/config/sections/data/vla_data_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/data/web_dataset_section.py` | 23 | WebDatasetSection | `core/config/sections/data/web_dataset_section.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/dual_system.py` | 61 | DualSystemSection | `core/config/sections/dual_system.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/evaluation.py` | 16 | VLAEvalConfig | `core/config/sections/evaluation.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/llm.py` | 5 | — | `core/config/sections/llm.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/model/__init__.py` | 25 | — | `core/config/sections/model/__init__.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/model/action_config.py` | 65 | ActionConfig | `core/config/sections/model/action_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/model/action_tokens_config.py` | 21 | ActionTokensConfig | `core/config/sections/model/action_tokens_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/model/consistency_config.py` | 69 | ConsistencyConfig | `core/config/sections/model/consistency_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/model/dit_config.py` | 51 | DiTConfig | `core/config/sections/model/dit_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/model/flow_config.py` | 76 | FlowConfig | `core/config/sections/model/flow_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/model/halo_decoder_config.py` | 41 | HaloDecoderConfig | `core/config/sections/model/halo_decoder_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/model/llm_config.py` | 155 | LLMConfig | `core/config/sections/model/llm_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/model/moe_config.py` | 36 | MoEConfig | `core/config/sections/model/moe_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/model/vla_model_config.py` | 87 | VLAModelConfig | `core/config/sections/model/vla_model_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/model/world_model_config.py` | 137 | WorldModelConfig | `core/config/sections/model/world_model_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/monitoring/__init__.py` | 9 | — | `core/config/sections/monitoring/__init__.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/monitoring/vla_logging_config.py` | 27 | VLALoggingConfig | `core/config/sections/monitoring/vla_logging_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/monitoring/vla_viz_config.py` | 39 | VLAVizConfig | `core/config/sections/monitoring/vla_viz_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/train/__init__.py` | 11 | — | `core/config/sections/train/__init__.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/train/checkpoint_config.py` | 13 | CheckpointConfig | `core/config/sections/train/checkpoint_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/train/optimizer_config.py` | 49 | OptimizerConfig | `core/config/sections/train/optimizer_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/train/vla_train_config.py` | 48 | VLATrainConfig | `core/config/sections/train/vla_train_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/vision/__init__.py` | 17 | — | `core/config/sections/vision/__init__.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/vision/gated_cross_attention_config.py` | 22 | GatedCrossAttentionConfig | `core/config/sections/vision/gated_cross_attention_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/vision/lifting_config.py` | 98 | LiftingConfig | `core/config/sections/vision/lifting_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/vision/projector_config.py` | 56 | ProjectorConfig | `core/config/sections/vision/projector_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/vision/qformer_config.py` | 22 | QFormerConfig | `core/config/sections/vision/qformer_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/vision/vision_config.py` | 105 | VisionConfig | `core/config/sections/vision/vision_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/vision/vit_config.py` | 18 | ViTConfig | `core/config/sections/vision/vit_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/vita/__init__.py` | 7 | — | `core/config/sections/vita/__init__.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/vita/vita_model_config.py` | 29 | VitaModelConfig | `core/config/sections/vita/vita_model_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/vita/vita_toy_config.py` | 24 | VitaToyConfig | `core/config/sections/vita/vita_toy_config.py` | Move; preserve StrictModel YAML schemas |
| `config/sections/vita/vita_train_config.py` | 21 | VitaTrainConfig | `core/config/sections/vita/vita_train_config.py` | Move; preserve StrictModel YAML schemas |
| `config/tokens.py` | 113 | — | `core/config/tokens.py` | Move; preserve StrictModel YAML schemas |
| `config/trace.py` | 49 | — | `cli/trace.py` | Move; replace print() with loguru |

### `data_gen` (27 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `data_gen/__init__.py` | 7 | — | `data/generation/__init__.py` | Move |
| `data_gen/benchmark/__init__.py` | 6 | — | `data/generation/benchmark/__init__.py` | Move |
| `data_gen/benchmark/sim_depth_frame.py` | 17 | SimDepthFrame | `data/generation/benchmark/sim_depth_frame.py` | Move |
| `data_gen/benchmark/sim_depth_scenes.py` | 62 | SimDepthScenes | `data/generation/benchmark/sim_depth_scenes.py` | Move |
| `data_gen/benchmark/teacher_benchmark.py` | 39 | TeacherBenchmark | `data/generation/benchmark/teacher_benchmark.py` | Move |
| `data_gen/geometry/__init__.py` | 6 | — | `data/generation/geometry/__init__.py` | Move |
| `data_gen/geometry/da3_depth_cache.py` | 218 | DA3DepthCache | `data/generation/geometry/da3_depth_cache.py` | Move |
| `data_gen/geometry/da3_depth_estimator.py` | 101 | DA3DepthEstimator | `data/generation/geometry/da3_depth_estimator.py` | Move |
| `data_gen/geometry/depth_normal_estimator.py` | 65 | DepthNormalEstimator | `data/generation/geometry/depth_normal_estimator.py` | Move |
| `data_gen/geometry/edge_preserving_downsampler.py` | 51 | EdgePreservingDownsampler | `data/generation/geometry/edge_preserving_downsampler.py` | Move |
| `data_gen/geometry_cache.py` | 138 | GeometryCache | `data/generation/geometry_cache.py` | Move |
| `data_gen/geometry_encoding.py` | 50 | — | `data/generation/geometry_encoding.py` | Move |
| `data_gen/sim_replay/__init__.py` | 21 | — | `data/generation/sim_replay/__init__.py` | Move |
| `data_gen/sim_replay/aloha_replay_robot.py` | 49 | AlohaReplayRobot | `data/generation/sim_replay/aloha_replay_robot.py` | Move |
| `data_gen/sim_replay/frame_recorder.py` | 49 | FrameRecorder | `data/generation/sim_replay/frame_recorder.py` | Move |
| `data_gen/sim_replay/g1_replay_robot.py` | 49 | G1ReplayRobot | `data/generation/sim_replay/g1_replay_robot.py` | Move |
| `data_gen/sim_replay/replay_robot.py` | 57 | ReplayRobot | `data/generation/sim_replay/replay_robot.py` | Move |
| `data_gen/sim_replay/sim_replay_pipeline.py` | 222 | SimReplayPipeline | `data/generation/sim_replay/sim_replay_pipeline.py` | Move |
| `data_gen/streaming_builder.py` | 259 | RobotStreamingBuilder | `data/generation/streaming_builder.py` | Move |
| `data_gen/teachers/__init__.py` | 24 | — | `data/generation/teachers/__init__.py` | Move |
| `data_gen/teachers/da3_network.py` | 76 | DA3Network | `data/generation/teachers/da3_network.py` | Move |
| `data_gen/teachers/da3_teacher.py` | 101 | DA3Teacher | `data/generation/teachers/da3_teacher.py` | Move |
| `data_gen/teachers/geometry_labels.py` | 38 | GeometryLabels | `data/generation/teachers/geometry_labels.py` | Move |
| `data_gen/teachers/geometry_teacher.py` | 21 | GeometryTeacher | `data/generation/teachers/geometry_teacher.py` | Move |
| `data_gen/teachers/moge_teacher.py` | 91 | MoGeTeacher | `data/generation/teachers/moge_teacher.py` | Move |
| `data_gen/teachers/simulator_labels.py` | 22 | SimulatorLabels | `data/generation/teachers/simulator_labels.py` | Move |
| `data_gen/teachers/tiled_geometry_teacher.py` | 119 | TiledGeometryTeacher | `data/generation/teachers/tiled_geometry_teacher.py` | Move |

### `dataloader` (44 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `dataloader/__init__.py` | 6 | — | `data/datasets/__init__.py` | Move |
| `dataloader/action_state_normalizer.py` | 108 | ActionStateNormalizer | `data/datasets/action_state_normalizer.py` | Move |
| `dataloader/airoa_moma_dataset/__init__.py` | 31 | — | `data/datasets/airoa_moma_dataset/__init__.py` | Move |
| `dataloader/airoa_moma_dataset/airoa_moma_config.py` | 50 | AiroaMomaConfig | `data/datasets/airoa_moma_dataset/airoa_moma_config.py` | Move |
| `dataloader/airoa_moma_dataset/airoa_moma_dataset.py` | 311 | AiroaMomaDataset | `data/datasets/airoa_moma_dataset/airoa_moma_dataset.py` | Move |
| `dataloader/airoa_moma_dataset/common.py` | 76 | — | `data/datasets/airoa_moma_dataset/airoa_moma_dataset_io.py` | Move; rename common.py |
| `dataloader/airoa_moma_dataset/episode_jsonl.py` | 172 | — | `data/datasets/airoa_moma_dataset/episode_jsonl.py` | Move |
| `dataloader/airoa_moma_dataset/moma_episode_index.py` | 207 | MomaEpisodeIndexMixin | `data/datasets/airoa_moma_dataset/moma_episode_index.py` | Move |
| `dataloader/airoa_moma_dataset/moma_prompt.py` | 83 | MomaPromptMixin | `data/datasets/airoa_moma_dataset/moma_prompt.py` | Move |
| `dataloader/droid_dataset/__init__.py` | 52 | — | `data/datasets/droid_dataset/__init__.py` | Move |
| `dataloader/droid_dataset/common.py` | 98 | — | `data/datasets/droid_dataset/droid_dataset_io.py` | Move; rename common.py |
| `dataloader/droid_dataset/droid_config.py` | 71 | DROIDConfig | `data/datasets/droid_dataset/droid_config.py` | Move |
| `dataloader/droid_dataset/droid_dataset.py` | 478 | DROIDDataset | `data/datasets/droid_dataset/droid_dataset.py` | Move |
| `dataloader/droid_dataset/droid_episode_index.py` | 202 | DroidEpisodeIndexMixin | `data/datasets/droid_dataset/droid_episode_index.py` | Move |
| `dataloader/droid_dataset/droid_prompt.py` | 101 | DroidPromptMixin | `data/datasets/droid_dataset/droid_prompt.py` | Move |
| `dataloader/droid_dataset/frame_store.py` | 77 | FrameStore | `data/datasets/droid_dataset/frame_store.py` | Move |
| `dataloader/droid_dataset/joint_scaler.py` | 66 | JointScaler | `data/datasets/droid_dataset/joint_scaler.py` | Move |
| `dataloader/embodiment_slots.py` | 59 | EmbodimentSlots | `data/datasets/embodiment_slots.py` | Move |
| `dataloader/eo_dataset/__init__.py` | 45 | — | `data/datasets/eo_dataset/__init__.py` | Move |
| `dataloader/eo_dataset/common.py` | 243 | — | `data/datasets/eo_dataset/eo_dataset_io.py` | Move; rename common.py |
| `dataloader/eo_dataset/eo_dataset.py` | 525 | EODataset | `data/datasets/eo_dataset/eo_dataset.py` | Move |
| `dataloader/eo_dataset/eo_dataset_config.py` | 46 | EODatasetConfig | `data/datasets/eo_dataset/eo_dataset_config.py` | Move |
| `dataloader/hf_streaming/__init__.py` | 277 | — | `data/datasets/hf_streaming/__init__.py` | Move |
| `dataloader/hf_streaming/airbot_mmk2_dataset.py` | 332 | AirbotMMK2Dataset | `data/datasets/hf_streaming/airbot_mmk2_dataset.py` | Move |
| `dataloader/hf_streaming/egocentric_dataset.py` | 1119 | StreamingEgocentricDataset | `data/datasets/hf_streaming/egocentric_dataset.py` | Move |
| `dataloader/hf_streaming/hf_streaming_config.py` | 88 | HFStreamingConfig | `data/datasets/hf_streaming/hf_streaming_config.py` | Move |
| `dataloader/hf_streaming/hf_streaming_dataset.py` | 277 | StreamingRobotDataset | `data/datasets/hf_streaming/hf_streaming_dataset.py` | Move |
| `dataloader/hf_streaming/libero_dataset.py` | 268 | StreamingLiberoDataset | `data/datasets/hf_streaming/libero_dataset.py` | Move |
| `dataloader/hf_streaming/pretrain_mix_dataset.py` | 97 | PretrainMixDataset | `data/datasets/hf_streaming/pretrain_mix_dataset.py` | Move |
| `dataloader/horizon_sampler.py` | 162 | HorizonWindowSampler | `data/datasets/horizon_sampler.py` | Move |
| `dataloader/language_dataset/__init__.py` | 28 | — | `data/datasets/language_dataset/__init__.py` | Move |
| `dataloader/language_dataset/common.py` | 50 | — | `data/datasets/language_dataset/language_dataset_io.py` | Move; rename common.py |
| `dataloader/language_dataset/language_dataset.py` | 76 | LanguageDataset | `data/datasets/language_dataset/language_dataset.py` | Move |
| `dataloader/language_dataset/language_dataset_config.py` | 35 | LanguageDatasetConfig | `data/datasets/language_dataset/language_dataset_config.py` | Move |
| `dataloader/language_dataset/language_prompt_builder.py` | 82 | LanguagePromptBuilder | `data/datasets/language_dataset/language_prompt_builder.py` | Move |
| `dataloader/language_dataset/language_sample_builder.py` | 59 | LanguageSampleBuilder | `data/datasets/language_dataset/language_sample_builder.py` | Move |
| `dataloader/language_dataset/language_window.py` | 19 | LanguageWindow | `data/datasets/language_dataset/language_window.py` | Move |
| `dataloader/language_dataset/language_window_generator.py` | 37 | LanguageWindowGenerator | `data/datasets/language_dataset/language_window_generator.py` | Move |
| `dataloader/language_dataset/story_chunks.py` | 20 | — | `data/datasets/language_dataset/story_chunks.py` | Move |
| `dataloader/language_dataset/streaming_language_dataset.py` | 82 | StreamingLanguageDataset | `data/datasets/language_dataset/streaming_language_dataset.py` | Move |
| `dataloader/language_dataset/text_frame_renderer.py` | 73 | TextFrameRenderer | `data/datasets/language_dataset/text_frame_renderer.py` | Move |
| `dataloader/simulation_bc_dataset.py` | 633 | _SimCameraTrack, _SimEpisode, SimulationBCDataset | `data/datasets/simulation_bc_dataset.py` | Move |
| `dataloader/toy_dots/__init__.py` | 5 | — | `data/datasets/toy_dots/__init__.py` | Move |
| `dataloader/toy_dots/dot_reach_task.py` | 56 | DotReachTask | `data/datasets/toy_dots/dot_reach_task.py` | Move |

### `dual_system` (22 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `dual_system/__init__.py` | 33 | — | `dual_system/__init__.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/config.py` | 197 | DualSystemConfig | `dual_system/config.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/controller.py` | 73 | DualSystemController | `dual_system/controller.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/latent/__init__.py` | 27 | — | `dual_system/latent/__init__.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/latent/act_token_latent.py` | 31 | ActTokenLatent | `dual_system/latent/act_token_latent.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/latent/language_latent.py` | 13 | LanguageLatent | `dual_system/latent/language_latent.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/latent/last_hidden_latent.py` | 12 | LastHiddenLatent | `dual_system/latent/last_hidden_latent.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/latent/latent_bridge.py` | 64 | LatentBridge | `dual_system/latent/latent_bridge.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/latent/latent_extractor.py` | 17 | LatentExtractor | `dual_system/latent/latent_extractor.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/latent/latent_extractor_registry.py` | 52 | — | `dual_system/latent/latent_extractor_registry.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/latent/middle_layer_latent.py` | 16 | MiddleLayerLatent | `dual_system/latent/middle_layer_latent.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/latent/pooled_latent.py` | 26 | PooledLatent | `dual_system/latent/pooled_latent.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/latent/sequence_slices.py` | 8 | — | `dual_system/latent/sequence_slices.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/model/__init__.py` | 12 | — | `dual_system/model/__init__.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/model/dual_system_losses.py` | 19 | DualSystemLosses | `dual_system/model/dual_system_losses.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/model/dual_system_vla.py` | 157 | DualSystemVLA | `dual_system/model/dual_system_vla.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/system1/__init__.py` | 14 | — | `dual_system/system1/__init__.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/system1/action_transformer.py` | 52 | ActionTransformer | `dual_system/system1/action_transformer.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/system1/fast_observation_encoder.py` | 30 | FastObservationEncoder | `dual_system/system1/fast_observation_encoder.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/system1/perceiver_resampler.py` | 26 | PerceiverResampler | `dual_system/system1/perceiver_resampler.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/system1/system1_policy.py` | 130 | System1Policy | `dual_system/system1/system1_policy.py` | Keep package (split >200-line / multi-class files) |
| `dual_system/system2.py` | 101 | System2 | `dual_system/system2.py` | Keep package (split >200-line / multi-class files) |

### `exceptions` (8 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `exceptions/__init__.py` | 35 | — | `core/exceptions/__init__.py` | Move |
| `exceptions/checkpoint_not_found_error.py` | 10 | CheckpointNotFoundError | `core/exceptions/checkpoint_not_found_error.py` | Move |
| `exceptions/dataset_not_found_error.py` | 10 | DatasetNotFoundError | `core/exceptions/dataset_not_found_error.py` | Move |
| `exceptions/evaluation_error.py` | 10 | EvaluationError | `core/exceptions/evaluation_error.py` | Move |
| `exceptions/halo_vla_config_error.py` | 15 | HaloVLAConfigError | `core/exceptions/halo_vla_config_error.py` | Move |
| `exceptions/halo_vla_error.py` | 13 | HaloVLAError | `core/exceptions/halo_vla_error.py` | Move |
| `exceptions/model_input_error.py` | 11 | ModelInputError | `core/exceptions/model_input_error.py` | Move |
| `exceptions/model_state_error.py` | 11 | ModelStateError | `core/exceptions/model_state_error.py` | Move |

### `hub` (4 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `hub/__init__.py` | 6 | — | `hub/__init__.py` | Keep package (split >200-line / multi-class files) |
| `hub/checkpoint_publisher.py` | 55 | CheckpointPublisher | `hub/checkpoint_publisher.py` | Keep package (split >200-line / multi-class files) |
| `hub/dataset_publisher.py` | 108 | DatasetPublisher | `hub/dataset_publisher.py` | Keep package (split >200-line / multi-class files) |
| `hub/hf_webdataset_cache.py` | 112 | HFWebDatasetCache | `hub/hf_webdataset_cache.py` | Keep package (split >200-line / multi-class files) |

### `inference` (16 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `inference/__init__.py` | 7 | — | `evaluation/__init__.py` | Move |
| `inference/action_token_decoder.py` | 50 | ActionTokenDecoder | `evaluation/action_token_decoder.py` | Move |
| `inference/dataset_evaluation.py` | 109 | — | `evaluation/dataset_evaluation.py` | Move |
| `inference/dream.py` | 20 | Dream | `evaluation/dream.py` | Move |
| `inference/generation.py` | 107 | — | `evaluation/generation.py` | Move |
| `inference/interactive.py` | 102 | — | `evaluation/interactive.py` | Move; replace print() with loguru |
| `inference/language_dreamer.py` | 75 | LanguageDreamer | `evaluation/language_dreamer.py` | Move |
| `inference/model_loader.py` | 37 | — | `evaluation/model_loader.py` | Move |
| `inference/preprocessing.py` | 40 | — | `evaluation/preprocessing.py` | Move |
| `inference/rollout/__init__.py` | 16 | — | `evaluation/rollout/__init__.py` | Move |
| `inference/rollout/aloha_backend.py` | 80 | AlohaBackend | `evaluation/rollout/aloha_backend.py` | Move |
| `inference/rollout/chunk_policy.py` | 132 | ChunkPolicy | `evaluation/rollout/chunk_policy.py` | Move |
| `inference/rollout/g1_backend.py` | 69 | G1Backend | `evaluation/rollout/g1_backend.py` | Move |
| `inference/rollout/hand_pose.py` | 20 | HandPose | `evaluation/rollout/hand_pose.py` | Move |
| `inference/rollout/rollout_evaluator.py` | 137 | RolloutEvaluator | `evaluation/rollout/rollout_evaluator.py` | Move |
| `inference/rollout/sim_backend.py` | 80 | SimBackend | `evaluation/rollout/sim_backend.py` | Move |

### `metrics` (11 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `metrics/__init__.py` | 12 | — | `metrics/__init__.py` | Keep |
| `metrics/action/__init__.py` | 23 | — | `metrics/quality/__init__.py` | Move; rename common.py |
| `metrics/action/action_chunk_accuracy_metric.py` | 56 | ActionChunkAccuracyMetric | `metrics/quality/action_chunk_accuracy_metric.py` | Move; rename common.py |
| `metrics/action/action_l1_metric.py` | 88 | ActionL1Metric | `metrics/quality/action_l1_metric.py` | Move; rename common.py |
| `metrics/action/action_mse_metric.py` | 58 | ActionMSEMetric | `metrics/quality/action_mse_metric.py` | Move; rename common.py |
| `metrics/action/common.py` | 15 | — | `metrics/quality/action_stats.py` | Move; rename common.py |
| `metrics/action/trajectory_smoothness_metric.py` | 62 | TrajectorySmoothnessMetric | `metrics/quality/trajectory_smoothness_metric.py` | Move; rename common.py |
| `metrics/base.py` | 53 | RoboticsMetricBase | `core/base_metric.py` | Move base interface to core/ |
| `metrics/geometry/__init__.py` | 6 | — | `metrics/quality/__init__.py` | Move |
| `metrics/geometry/boundary_f1.py` | 73 | BoundaryF1 | `metrics/quality/boundary_f1.py` | Move |
| `metrics/geometry/geometry_errors.py` | 21 | GeometryErrors | `metrics/quality/geometry_errors.py` | Move |

### `models` (51 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `models/__init__.py` | 6 | — | `nn/models/__init__.py` | Merge into nn/models/ |
| `models/consistency/__init__.py` | 14 | — | `nn/models/consistency/__init__.py` | Move |
| `models/consistency/consistency_dry_run.py` | 128 | ConsistencyDryRun | `nn/models/consistency/consistency_dry_run.py` | Move |
| `models/consistency/depth_action_consistency.py` | 228 | DepthActionConsistency | `nn/models/consistency/depth_action_consistency.py` | Move |
| `models/consistency/moving_camera_consistency.py` | 121 | MovingCameraConsistency | `nn/models/consistency/moving_camera_consistency.py` | Move |
| `models/consistency/multi_hypothesis_consistency.py` | 107 | MultiHypothesisDepthConsistency | `nn/models/consistency/multi_hypothesis_consistency.py` | Move |
| `models/consistency/residual_penalty.py` | 16 | — | `losses/regularizers/residual_penalty.py` | Move to losses/regularizers/ |
| `models/consistency/static_camera_consistency.py` | 114 | StaticCameraConsistency | `nn/models/consistency/static_camera_consistency.py` | Move |
| `models/halo_vla/__init__.py` | 13 | — | `nn/models/halo_vla/__init__.py` | Move |
| `models/halo_vla/flow_action_head_mixin.py` | 252 | FlowActionHeadMixin | `nn/models/halo_vla/flow_action_head_mixin.py` | Move |
| `models/halo_vla/halo_vlm.py` | 795 | HaloVLM | `nn/models/halo_vla/halo_vlm.py` | Move |
| `models/halo_vla/lora_linear.py` | 39 | LoRALinear | `nn/models/halo_vla/lora_linear.py` | Move |
| `models/halo_vla/pretrained_lora_adapter.py` | 72 | PretrainedLoRAAdapter | `nn/models/halo_vla/pretrained_lora_adapter.py` | Move |
| `models/halo_vla/visual_prediction_mixin.py` | 231 | VisualPredictionMixin | `nn/models/halo_vla/visual_prediction_mixin.py` | Move |
| `models/kinematics/__init__.py` | 7 | — | `nn/models/kinematics/__init__.py` | Move |
| `models/kinematics/camera_rig.py` | 63 | CameraRig | `nn/models/kinematics/camera_rig.py` | Move |
| `models/kinematics/kinematic_tree.py` | 143 | KinematicTree | `nn/models/kinematics/kinematic_tree.py` | Move |
| `models/kinematics/torch_kinematics.py` | 154 | TorchKinematics | `nn/models/kinematics/torch_kinematics.py` | Move |
| `models/language_decoder.py` | 106 | PretrainedLanguageDecoder | `nn/models/language_decoder.py` | Move |
| `models/llm_registry.py` | 174 | — | `nn/models/llm_registry.py` | Move |
| `models/lora_targets.py` | 82 | — | `nn/models/lora_targets.py` | Move |
| `models/omni/__init__.py` | 5 | — | `nn/models/omni/__init__.py` | Move |
| `models/omni/native_vlm_decoder.py` | 337 | NativeVLMDecoder | `nn/models/omni/native_vlm_decoder.py` | Move |
| `models/ouro_backbone.py` | 131 | — | `nn/models/ouro_backbone.py` | Move |
| `models/sa2va_text_tower.py` | 84 | — | `nn/models/sa2va_text_tower.py` | Move |
| `models/vision_encoders/__init__.py` | 30 | — | `nn/models/vision/vision_encoders/__init__.py` | Move |
| `models/vision_encoders/hf_vision_encoder.py` | 126 | HFVisionEncoder | `nn/models/vision/vision_encoders/hf_vision_encoder.py` | Move |
| `models/vision_encoders/timm_vision_encoder.py` | 81 | TimmVisionEncoder | `nn/models/vision/vision_encoders/timm_vision_encoder.py` | Move |
| `models/vision_encoders/vision_encoder_info.py` | 13 | VisionEncoderInfo | `nn/models/vision/vision_encoders/vision_encoder_info.py` | Move |
| `models/vision_encoders/vision_encoder_registry.py` | 141 | — | `nn/models/vision/vision_encoders/vision_encoder_registry.py` | Move |
| `models/visual_prediction/__init__.py` | 7 | — | `nn/models/visual_prediction/__init__.py` | Move |
| `models/visual_prediction/dino_target_cache.py` | 217 | DinoTargetCache | `nn/models/visual_prediction/dino_target_cache.py` | Move |
| `models/visual_prediction/dino_target_encoder.py` | 78 | DinoTargetEncoder | `nn/models/visual_prediction/dino_target_encoder.py` | Move |
| `models/visual_prediction/frame_target_assembler.py` | 117 | — | `nn/models/visual_prediction/frame_target_assembler.py` | Move |
| `models/visual_prediction/geometry_loss.py` | 152 | GeometryLoss | `losses/objectives/geometry_loss.py` | Move to losses/objectives/ |
| `models/visual_prediction/losses.py` | 102 | — | `losses/composite/visual_prediction_loss.py` | Move to losses/composite/ |
| `models/visual_prediction/mean_flow.py` | 382 | MeanFlow | `nn/models/visual_prediction/mean_flow.py` | Move |
| `models/visual_prediction/multi_scale_derivative_loss.py` | 89 | MultiScaleDerivativeLoss | `losses/objectives/multi_scale_derivative_loss.py` | Move to losses/objectives/ |
| `models/visual_prediction/observed_frame.py` | 24 | — | `nn/models/visual_prediction/observed_frame.py` | Move |
| `models/visual_prediction/optical_flow_loss.py` | 48 | OpticalFlowLoss | `losses/objectives/optical_flow_loss.py` | Move to losses/objectives/ |
| `models/visual_prediction/rgb_frame_predictor.py` | 1083 | RGBFramePredictor | `nn/models/visual_prediction/rgb_frame_predictor.py` | Move |
| `models/visual_prediction/temporal_gradient_loss.py` | 43 | TemporalGradientMatchingLoss | `losses/objectives/temporal_gradient_loss.py` | Move to losses/objectives/ |
| `models/visual_prediction/world_model_targets.py` | 120 | WorldModelTargets | `nn/models/visual_prediction/world_model_targets.py` | Move |
| `models/vita/__init__.py` | 9 | — | `nn/models/vita/__init__.py` | Move |
| `models/vita/feature_vita_builder.py` | 66 | FeatureVitaBuilder | `nn/models/vita/feature_vita_builder.py` | Move |
| `models/vita/feature_vita_policy.py` | 77 | FeatureVitaPolicy | `nn/models/vita/feature_vita_policy.py` | Move |
| `models/vita/toy_text_encoder.py` | 27 | ToyTextEncoder | `nn/models/vita/toy_text_encoder.py` | Move |
| `models/vita/toy_vision_encoder.py` | 52 | ToyVisionEncoder | `nn/models/vita/toy_vision_encoder.py` | Move |
| `models/vita/vita_loss.py` | 86 | VitaLoss | `losses/objectives/vita_loss.py` | Move to losses/objectives/ |
| `models/vita/vita_policy.py` | 80 | VitaPolicy | `nn/models/vita/vita_policy.py` | Move |
| `models/vita/vita_policy_builder.py` | 63 | VitaPolicyBuilder | `nn/models/vita/vita_policy_builder.py` | Move |

### `nn` (70 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `nn/__init__.py` | 6 | — | `nn/__init__.py` | Keep |
| `nn/attention/__init__.py` | 7 | — | `nn/layers/attention/__init__.py` | Move |
| `nn/attention/attention_mask.py` | 31 | — | `nn/layers/attention/attention_mask.py` | Move |
| `nn/attention/gated_cross_attention_block.py` | 42 | GatedCrossAttentionBlock | `nn/blocks/attention/gated_cross_attention_block.py` | Move |
| `nn/attention/head_attention.py` | 67 | HeadAttn | `nn/layers/attention/head_attention.py` | Move |
| `nn/attention/multi_head_attention.py` | 69 | MultiHeadAttn | `nn/layers/attention/multi_head_attention.py` | Move |
| `nn/backbones/__init__.py` | 8 | — | `nn/models/backbones/__init__.py` | Move under nn/models/ |
| `nn/backbones/decoder_transformer.py` | 81 | DecoderTransformer | `nn/models/backbones/decoder_transformer.py` | Move under nn/models/ |
| `nn/backbones/dit.py` | 245 | DiT | `nn/models/backbones/dit.py` | Move under nn/models/ |
| `nn/backbones/patch_embedding.py` | 29 | PatchEmb | `nn/layers/embeddings/patch_embedding.py` | Move under nn/layers/ |
| `nn/backbones/vision_transformer.py` | 66 | VisTransformer | `nn/models/backbones/vision_transformer.py` | Move under nn/models/ |
| `nn/blocks/__init__.py` | 19 | — | `nn/blocks/__init__.py` | Keep in nn/blocks/ |
| `nn/blocks/act_flow_block.py` | 60 | ACTFlowBlock | `nn/blocks/act_flow_block.py` | Keep in nn/blocks/ |
| `nn/blocks/dit_block.py` | 62 | DiTBlock | `nn/blocks/dit_block.py` | Keep in nn/blocks/ |
| `nn/blocks/feed_forward.py` | 20 | FeedForward | `nn/blocks/feed_forward.py` | Keep in nn/blocks/ |
| `nn/blocks/qformer_layer.py` | 57 | QFormerLayer | `nn/blocks/qformer_layer.py` | Keep in nn/blocks/ |
| `nn/blocks/spatial_context_cross_attn.py` | 67 | SpatialContextCrossAttention | `nn/blocks/spatial_context_cross_attn.py` | Keep in nn/blocks/ |
| `nn/blocks/temporal_dit_block.py` | 78 | TemporalDiTBlock | `nn/blocks/temporal_dit_block.py` | Keep in nn/blocks/ |
| `nn/blocks/transformer_block.py` | 72 | TransformerBlock | `nn/blocks/transformer_block.py` | Keep in nn/blocks/ |
| `nn/heads/__init__.py` | 21 | — | `nn/blocks/heads/__init__.py` | Move under nn/blocks/ |
| `nn/heads/ego_motion_head.py` | 63 | EgoMotionHead | `nn/blocks/heads/ego_motion_head.py` | Move under nn/blocks/ |
| `nn/heads/flow_action_decoder.py` | 130 | FlowActionDecoder | `nn/blocks/heads/flow_action_decoder.py` | Move under nn/blocks/ |
| `nn/heads/latent_spatial_prior.py` | 63 | LatentSpatialPrior | `nn/blocks/heads/latent_spatial_prior.py` | Move under nn/blocks/ |
| `nn/heads/lm_head.py` | 23 | LMHead | `nn/blocks/heads/lm_head.py` | Move under nn/blocks/ |
| `nn/heads/modality_pixel_head.py` | 41 | ModalityPixelHead | `nn/blocks/heads/modality_pixel_head.py` | Move under nn/blocks/ |
| `nn/heads/repa_projector.py` | 39 | RepaProjector | `nn/blocks/heads/repa_projector.py` | Move under nn/blocks/ |
| `nn/heads/sde_flow_sampler.py` | 166 | SDEFlowSampler | `nn/blocks/heads/sde_flow_sampler.py` | Move under nn/blocks/ |
| `nn/heads/state_encoder.py` | 74 | StateEncoder | `nn/blocks/heads/state_encoder.py` | Move under nn/blocks/ |
| `nn/lifting/__init__.py` | 7 | — | `nn/blocks/lifting/__init__.py` | Move under nn/blocks/ |
| `nn/lifting/lifting_metrics.py` | 115 | LiftingMetrics | `nn/blocks/lifting/lifting_metrics.py` | Move under nn/blocks/ |
| `nn/lifting/lifting_output.py` | 18 | LiftingOutput | `nn/blocks/lifting/lifting_output.py` | Move under nn/blocks/ |
| `nn/lifting/spatial_lifter.py` | 237 | SpatialLifter | `nn/blocks/lifting/spatial_lifter.py` | Move under nn/blocks/ |
| `nn/moe/__init__.py` | 10 | — | `nn/layers/moe/__init__.py` | Move |
| `nn/moe/best_k_router.py` | 27 | BestKRouter | `nn/layers/moe/best_k_router.py` | Move |
| `nn/moe/deepseek_moe.py` | 53 | DeepseekMoE | `nn/blocks/moe/deepseek_moe.py` | Move |
| `nn/moe/expert.py` | 29 | Expert | `nn/layers/moe/expert.py` | Move |
| `nn/moe/noisy_best_k_router.py` | 35 | NoiseBestKRouter | `nn/layers/moe/noisy_best_k_router.py` | Move |
| `nn/moe/registry.py` | 24 | — | `nn/layers/moe/registry.py` | Move |
| `nn/moe/router.py` | 33 | Router | `nn/layers/moe/router.py` | Move |
| `nn/mot/__init__.py` | 9 | — | `nn/layers/mot/__init__.py` | Move |
| `nn/mot/expert_assignment.py` | 35 | ExpertAssignment | `nn/layers/mot/expert_assignment.py` | Move |
| `nn/mot/mot_block.py` | 47 | MoTBlock | `nn/blocks/mot/mot_block.py` | Move |
| `nn/mot/mot_joint_attention.py` | 70 | MoTJointAttention | `nn/blocks/mot/mot_joint_attention.py` | Move |
| `nn/mot/mot_transformer.py` | 96 | MoTTransformer | `nn/models/mot/mot_transformer.py` | Move |
| `nn/mot/per_expert.py` | 39 | PerExpert | `nn/layers/mot/per_expert.py` | Move |
| `nn/positional/__init__.py` | 18 | — | `nn/layers/positional/__init__.py` | Move |
| `nn/positional/learned_positional_encoding.py` | 39 | LearnedPositionalEncoding | `nn/layers/positional/learned_positional_encoding.py` | Move |
| `nn/positional/positional_encoding.py` | 24 | PositionalEncoding | `nn/layers/positional/positional_encoding.py` | Move |
| `nn/positional/registry.py` | 21 | — | `nn/layers/positional/registry.py` | Move |
| `nn/positional/rotary_positional_encoding.py` | 57 | RotaryPositionalEncoding | `nn/layers/positional/rotary_positional_encoding.py` | Move |
| `nn/positional/scalar_timestep_embedder.py` | 43 | ScalarTimestepEmbedder | `nn/layers/positional/scalar_timestep_embedder.py` | Move |
| `nn/positional/sinusoidal_time_embedding.py` | 30 | SinusoidalTimeEmbedding | `nn/layers/positional/sinusoidal_time_embedding.py` | Move |
| `nn/projectors/__init__.py` | 16 | — | `nn/blocks/projectors/__init__.py` | Move under nn/blocks/ |
| `nn/projectors/gated_cross_attention_projector.py` | 75 | GatedCrossAttentionProjector | `nn/blocks/projectors/gated_cross_attention_projector.py` | Move under nn/blocks/ |
| `nn/projectors/image_projector.py` | 31 | ImageProjector | `nn/blocks/projectors/image_projector.py` | Move under nn/blocks/ |
| `nn/projectors/pixel_unshuffle_projector.py` | 63 | PixelUnshuffleProjector | `nn/blocks/projectors/pixel_unshuffle_projector.py` | Move under nn/blocks/ |
| `nn/projectors/qformer.py` | 82 | QFormer | `nn/blocks/projectors/qformer.py` | Move under nn/blocks/ |
| `nn/projectors/registry.py` | 79 | — | `nn/blocks/projectors/registry.py` | Move under nn/blocks/ |
| `nn/vita/__init__.py` | 27 | — | `nn/blocks/vita/__init__.py` | Move under nn/blocks/ |
| `nn/vita/action_decoder.py` | 74 | TemporalActionDecoder | `nn/blocks/vita/action_decoder.py` | Move under nn/blocks/ |
| `nn/vita/action_encoder.py` | 65 | ActionEncoder | `nn/blocks/vita/action_encoder.py` | Move under nn/blocks/ |
| `nn/vita/latent_flow.py` | 75 | LatentFlow | `nn/blocks/vita/latent_flow.py` | Move under nn/blocks/ |
| `nn/vita/qk_norm_attention.py` | 66 | QKNormAttention | `nn/layers/vita/qk_norm_attention.py` | Move under nn/layers/ |
| `nn/vita/rms_norm.py` | 28 | RMSNorm | `nn/layers/vita/rms_norm.py` | Move under nn/layers/ |
| `nn/vita/source_block.py` | 54 | SourceBlock | `nn/blocks/vita/source_block.py` | Move under nn/blocks/ |
| `nn/vita/source_qformer.py` | 100 | SourceQFormer | `nn/blocks/vita/source_qformer.py` | Move under nn/blocks/ |
| `nn/vita/temporal_residual_block.py` | 34 | TemporalResidualBlock | `nn/blocks/vita/temporal_residual_block.py` | Move under nn/blocks/ |
| `nn/vita/temporal_upsample_block.py` | 30 | TemporalUpsampleBlock | `nn/blocks/vita/temporal_upsample_block.py` | Move under nn/blocks/ |
| `nn/vita/velocity_block.py` | 48 | VelocityBlock | `nn/blocks/vita/velocity_block.py` | Move under nn/blocks/ |
| `nn/vita/velocity_network.py` | 63 | VelocityNetwork | `nn/blocks/vita/velocity_network.py` | Move under nn/blocks/ |

### `profiling` (11 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `profiling/__init__.py` | 22 | — | `metrics/performance/__init__.py` | Move |
| `profiling/inference_vla_wrapper.py` | 45 | InferenceHaloVLMWrapper | `metrics/performance/inference_vla_wrapper.py` | Move |
| `profiling/profile_component_builder.py` | 114 | ProfileComponentBuilder | `metrics/performance/profile_component_builder.py` | Move |
| `profiling/run_profile.py` | 124 | — | `metrics/performance/run_profile.py` | Move; replace print() with loguru |
| `profiling/stubs/__init__.py` | 17 | — | `metrics/performance/stubs/__init__.py` | Move |
| `profiling/stubs/stub_action_decoder.py` | 29 | StubActionDecoder | `metrics/performance/stubs/stub_action_decoder.py` | Move |
| `profiling/stubs/stub_decoder_transformer.py` | 22 | StubDecoderTransformer | `metrics/performance/stubs/stub_decoder_transformer.py` | Move |
| `profiling/stubs/stub_halo_vla.py` | 35 | StubHaloVLA | `metrics/performance/stubs/stub_halo_vla.py` | Move |
| `profiling/stubs/stub_patch_embed.py` | 16 | StubPatchEmbed | `metrics/performance/stubs/stub_patch_embed.py` | Move |
| `profiling/stubs/stub_transformer_block.py` | 26 | StubTransformerBlock | `metrics/performance/stubs/stub_transformer_block.py` | Move |
| `profiling/stubs/stub_vit.py` | 38 | StubViT | `metrics/performance/stubs/stub_vit.py` | Move |

### `prompts` (3 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `prompts/__init__.py` | 15 | — | `core/prompts/__init__.py` | Move |
| `prompts/prompt_template.py` | 200 | PromptTemplate | `core/prompts/prompt_template.py` | Move |
| `prompts/template_registry.py` | 127 | — | `core/prompts/template_registry.py` | Move |

### `rl` (85 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `rl/__init__.py` | 1 | — | `rl/__init__.py` | Keep package (split >200-line / multi-class files) |
| `rl/algorithms/__init__.py` | 25 | — | `rl/algorithms/__init__.py` | Keep package (split >200-line / multi-class files) |
| `rl/algorithms/advantage_estimator.py` | 30 | AdvantageEstimator | `rl/algorithms/advantage_estimator.py` | Keep package (split >200-line / multi-class files) |
| `rl/algorithms/algorithm_config.py` | 15 | AlgorithmConfig | `rl/algorithms/algorithm_config.py` | Keep package (split >200-line / multi-class files) |
| `rl/algorithms/grpo/__init__.py` | 6 | — | `rl/algorithms/grpo/__init__.py` | Keep package (split >200-line / multi-class files) |
| `rl/algorithms/grpo/group_advantage.py` | 28 | — | `rl/algorithms/grpo/group_advantage.py` | Keep package (split >200-line / multi-class files) |
| `rl/algorithms/grpo/grpo.py` | 115 | GRPO | `rl/algorithms/grpo/grpo.py` | Keep package (split >200-line / multi-class files) |
| `rl/algorithms/grpo/grpo_config.py` | 39 | GRPOConfig | `rl/algorithms/grpo/grpo_config.py` | Keep package (split >200-line / multi-class files) |
| `rl/algorithms/grpo_trainer.py` | 129 | GRPOTrainer | `rl/algorithms/grpo_trainer.py` | Keep package (split >200-line / multi-class files) |
| `rl/algorithms/on_policy_algorithm.py` | 69 | OnPolicyAlgorithm | `rl/algorithms/on_policy_algorithm.py` | Keep package (split >200-line / multi-class files) |
| `rl/algorithms/ppo/__init__.py` | 6 | — | `rl/algorithms/ppo/__init__.py` | Keep package (split >200-line / multi-class files) |
| `rl/algorithms/ppo/ppo.py` | 126 | PPO | `rl/algorithms/ppo/ppo.py` | Keep package (split >200-line / multi-class files) |
| `rl/algorithms/ppo/ppo_config.py` | 34 | PPOConfig | `rl/algorithms/ppo/ppo_config.py` | Keep package (split >200-line / multi-class files) |
| `rl/algorithms/ppo_trainer.py` | 162 | PPOTrainer | `rl/algorithms/ppo_trainer.py` | Keep package (split >200-line / multi-class files) |
| `rl/algorithms/recording_grpo_trainer.py` | 44 | RecordingGRPOTrainer | `rl/algorithms/recording_grpo_trainer.py` | Keep package (split >200-line / multi-class files) |
| `rl/algorithms/recording_ppo_trainer.py` | 44 | RecordingPPOTrainer | `rl/algorithms/recording_ppo_trainer.py` | Keep package (split >200-line / multi-class files) |
| `rl/bc/__init__.py` | 1 | — | `rl/bc/__init__.py` | Keep package (split >200-line / multi-class files) |
| `rl/bc/bc_trainer.py` | 59 | BCTrainer | `rl/bc/bc_trainer.py` | Keep package (split >200-line / multi-class files) |
| `rl/bc/demo_collector.py` | 48 | DemoCollector | `rl/bc/demo_collector.py` | Keep package (split >200-line / multi-class files) |
| `rl/bc/demonstrations.py` | 19 | Demonstrations | `rl/bc/demonstrations.py` | Keep package (split >200-line / multi-class files) |
| `rl/bc/trunk_pretrainer.py` | 52 | TrunkPretrainer | `rl/bc/trunk_pretrainer.py` | Keep package (split >200-line / multi-class files) |
| `rl/config/__init__.py` | 31 | — | `rl/config/__init__.py` | Keep package (split >200-line / multi-class files) |
| `rl/config/bc_config.py` | 17 | BCConfig | `rl/config/bc_config.py` | Keep package (split >200-line / multi-class files) |
| `rl/config/bimanual_config.py` | 28 | BimanualConfig | `rl/config/bimanual_config.py` | Keep package (split >200-line / multi-class files) |
| `rl/config/grpo_config.py` | 28 | GRPOConfig | `rl/config/grpo_config.py` | Keep package (split >200-line / multi-class files) |
| `rl/config/judge_config.py` | 35 | JudgeConfig | `rl/config/judge_config.py` | Keep package (split >200-line / multi-class files) |
| `rl/config/network_config.py` | 22 | NetworkConfig | `rl/config/network_config.py` | Keep package (split >200-line / multi-class files) |
| `rl/config/ppo_config.py` | 33 | PPOConfig | `rl/config/ppo_config.py` | Keep package (split >200-line / multi-class files) |
| `rl/config/pretrain_config.py` | 21 | PretrainConfig | `rl/config/pretrain_config.py` | Keep package (split >200-line / multi-class files) |
| `rl/config/rl_config.py` | 28 | RLConfig | `rl/config/rl_config.py` | Keep package (split >200-line / multi-class files) |
| `rl/config/rl_config_reader.py` | 36 | RLConfigReader | `rl/config/rl_config_reader.py` | Keep package (split >200-line / multi-class files) |
| `rl/config/rl_train_config.py` | 27 | TrainConfig | `rl/config/rl_train_config.py` | Keep package (split >200-line / multi-class files) |
| `rl/config/rl_viz_config.py` | 12 | RlVizConfig | `rl/config/rl_viz_config.py` | Keep package (split >200-line / multi-class files) |
| `rl/config/trunk_config.py` | 22 | TrunkConfig | `rl/config/trunk_config.py` | Keep package (split >200-line / multi-class files) |
| `rl/config/vlm_ppo_config.py` | 47 | VlmPpoConfig | `rl/config/vlm_ppo_config.py` | Keep package (split >200-line / multi-class files) |
| `rl/normalization/__init__.py` | 7 | — | `rl/normalization/__init__.py` | Keep package (split >200-line / multi-class files) |
| `rl/normalization/observation_normalizer.py` | 34 | ObservationNormalizer | `rl/normalization/observation_normalizer.py` | Keep package (split >200-line / multi-class files) |
| `rl/normalization/reward_scaler.py` | 39 | RewardScaler | `rl/normalization/reward_scaler.py` | Keep package (split >200-line / multi-class files) |
| `rl/normalization/running_mean_std.py` | 35 | RunningMeanStd | `rl/normalization/running_mean_std.py` | Keep package (split >200-line / multi-class files) |
| `rl/pipelines/__init__.py` | 1 | — | `rl/pipelines/__init__.py` | Keep package (split >200-line / multi-class files) |
| `rl/pipelines/mujoco_rl_evaluator.py` | 44 | Evaluator | `rl/pipelines/mujoco_rl_evaluator.py` | Keep package (split >200-line / multi-class files) |
| `rl/pipelines/mujoco_rl_trainer.py` | 192 | Trainer | `rl/pipelines/mujoco_rl_trainer.py` | Keep package (split >200-line / multi-class files) |
| `rl/pipelines/rl_checkpoint.py` | 30 | RLCheckpoint | `rl/pipelines/rl_checkpoint.py` | Keep package (split >200-line / multi-class files) |
| `rl/pipelines/run_logger.py` | 40 | RunLogger | `rl/pipelines/run_logger.py` | Keep package (split >200-line / multi-class files) |
| `rl/pipelines/vlm_ppo_pipeline.py` | 378 | VlmPpoPipeline | `rl/pipelines/vlm_ppo_pipeline.py` | Keep package (split >200-line / multi-class files) |
| `rl/policy/__init__.py` | 30 | — | `rl/policy/__init__.py` | Keep package (split >200-line / multi-class files) |
| `rl/policy/actor.py` | 23 | Actor | `rl/policy/actor.py` | Keep package (split >200-line / multi-class files) |
| `rl/policy/critic.py` | 19 | Critic | `rl/policy/critic.py` | Keep package (split >200-line / multi-class files) |
| `rl/policy/flow_actor.py` | 79 | FlowActor | `rl/policy/flow_actor.py` | Keep package (split >200-line / multi-class files) |
| `rl/policy/gaussian_policy.py` | 44 | GaussianPolicy | `rl/policy/gaussian_policy.py` | Keep package (split >200-line / multi-class files) |
| `rl/policy/hale_trunk.py` | 262 | HaleTrunk | `rl/policy/hale_trunk.py` | Keep package (split >200-line / multi-class files) |
| `rl/policy/image_resizer.py` | 21 | ImageResizer | `rl/policy/image_resizer.py` | Keep package (split >200-line / multi-class files) |
| `rl/policy/mlp.py` | 43 | MLP | `rl/policy/mlp.py` | Keep package (split >200-line / multi-class files) |
| `rl/policy/normalized_mlp.py` | 29 | NormalizedMLP | `rl/policy/normalized_mlp.py` | Keep package (split >200-line / multi-class files) |
| `rl/policy/policy_checkpoint.py` | 39 | PolicyCheckpoint | `rl/policy/policy_checkpoint.py` | Keep package (split >200-line / multi-class files) |
| `rl/policy/prompt_encoder.py` | 61 | PromptEncoder | `rl/policy/prompt_encoder.py` | Keep package (split >200-line / multi-class files) |
| `rl/policy/sde_flow_policy.py` | 87 | SDEFlowPolicy | `rl/policy/sde_flow_policy.py` | Keep package (split >200-line / multi-class files) |
| `rl/policy/trunk_checkpoint.py` | 34 | TrunkCheckpoint | `rl/policy/trunk_checkpoint.py` | Keep package (split >200-line / multi-class files) |
| `rl/policy/value_network.py` | 23 | ValueNetwork | `rl/policy/value_network.py` | Keep package (split >200-line / multi-class files) |
| `rl/registry.py` | 7 | — | `rl/registry.py` | Keep package (split >200-line / multi-class files) |
| `rl/rollout/__init__.py` | 10 | — | `rl/rollout/__init__.py` | Keep package (split >200-line / multi-class files) |
| `rl/rollout/advantage.py` | 45 | — | `rl/rollout/advantage.py` | Keep package (split >200-line / multi-class files) |
| `rl/rollout/episode.py` | 33 | Episode | `rl/rollout/episode.py` | Keep package (split >200-line / multi-class files) |
| `rl/rollout/episode_collector.py` | 82 | EpisodeCollector | `rl/rollout/episode_collector.py` | Keep package (split >200-line / multi-class files) |
| `rl/rollout/eval_result.py` | 18 | EvalResult | `rl/rollout/eval_result.py` | Keep package (split >200-line / multi-class files) |
| `rl/rollout/evaluator.py` | 29 | Evaluator | `rl/rollout/evaluator.py` | Keep package (split >200-line / multi-class files) |
| `rl/rollout/mujoco_episode.py` | 36 | Episode | `rl/rollout/mujoco_episode.py` | Keep package (split >200-line / multi-class files) |
| `rl/rollout/rollout_batch.py` | 37 | RolloutBatch | `rl/rollout/rollout_batch.py` | Keep package (split >200-line / multi-class files) |
| `rl/rollout/rollout_pool.py` | 54 | RolloutPool | `rl/rollout/rollout_pool.py` | Keep package (split >200-line / multi-class files) |
| `rl/rollout/rollout_worker.py` | 42 | RolloutWorker | `rl/rollout/rollout_worker.py` | Keep package (split >200-line / multi-class files) |
| `rl/rollout/step_collector.py` | 91 | StepCollector | `rl/rollout/step_collector.py` | Keep package (split >200-line / multi-class files) |
| `rl/rollout/worker_process.py` | 25 | — | `rl/rollout/worker_process.py` | Keep package (split >200-line / multi-class files) |
| `rl/vlm_reward/__init__.py` | 8 | — | `rl/vlm_reward/__init__.py` | Keep package (split >200-line / multi-class files) |
| `rl/vlm_reward/fidelity_result.py` | 23 | FidelityResult | `rl/vlm_reward/fidelity_result.py` | Keep package (split >200-line / multi-class files) |
| `rl/vlm_reward/judge_builder.py` | 24 | JudgeBuilder | `rl/vlm_reward/judge_builder.py` | Keep package (split >200-line / multi-class files) |
| `rl/vlm_reward/judge_fidelity.py` | 61 | JudgeFidelity | `rl/vlm_reward/judge_fidelity.py` | Keep package (split >200-line / multi-class files) |
| `rl/vlm_reward/judged_episode.py` | 34 | JudgedEpisode | `rl/vlm_reward/judged_episode.py` | Keep package (split >200-line / multi-class files) |
| `rl/vlm_reward/judged_rollout_pool.py` | 275 | JudgedRolloutPool | `rl/vlm_reward/judged_rollout_pool.py` | Keep package (split >200-line / multi-class files) |
| `rl/vlm_reward/reward_judge.py` | 26 | RewardJudge | `rl/vlm_reward/reward_judge.py` | Keep package (split >200-line / multi-class files) |
| `rl/vlm_reward/rollout_summary.py` | 40 | RolloutSummary | `rl/vlm_reward/rollout_summary.py` | Keep package (split >200-line / multi-class files) |
| `rl/vlm_reward/sim_height_judge.py` | 25 | SimHeightJudge | `rl/vlm_reward/sim_height_judge.py` | Keep package (split >200-line / multi-class files) |
| `rl/vlm_reward/vlm_model.py` | 70 | VlmModel | `rl/vlm_reward/vlm_model.py` | Keep package (split >200-line / multi-class files) |
| `rl/vlm_reward/vlm_models.py` | 22 | — | `rl/vlm_reward/vlm_models.py` | Keep package (split >200-line / multi-class files) |
| `rl/vlm_reward/vlm_rating_judge.py` | 32 | VlmRatingJudge | `rl/vlm_reward/vlm_rating_judge.py` | Keep package (split >200-line / multi-class files) |
| `rl/vlm_reward/vlm_yes_no_judge.py` | 29 | VlmYesNoJudge | `rl/vlm_reward/vlm_yes_no_judge.py` | Keep package (split >200-line / multi-class files) |

### `simulation` (43 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `simulation/__init__.py` | 7 | — | `simulation/__init__.py` | Keep package (split >200-line / multi-class files) |
| `simulation/assets/__init__.py` | 5 | — | `simulation/assets/__init__.py` | Keep package (split >200-line / multi-class files) |
| `simulation/assets/menagerie.py` | 66 | MenagerieAssets | `simulation/assets/menagerie.py` | Keep package (split >200-line / multi-class files) |
| `simulation/bimanual/__init__.py` | 1 | — | `simulation/bimanual/__init__.py` | Keep package (split >200-line / multi-class files) |
| `simulation/bimanual/arm.py` | 26 | Arm | `simulation/bimanual/arm.py` | Keep package (split >200-line / multi-class files) |
| `simulation/bimanual/bimanual_env.py` | 111 | BimanualEnv | `simulation/bimanual/bimanual_env.py` | Keep package (split >200-line / multi-class files) |
| `simulation/bimanual/datagen/__init__.py` | 1 | — | `simulation/bimanual/datagen/__init__.py` | Keep package (split >200-line / multi-class files) |
| `simulation/bimanual/datagen/demo_dataset.py` | 50 | DemoDataset | `simulation/bimanual/datagen/demo_dataset.py` | Keep package (split >200-line / multi-class files) |
| `simulation/bimanual/datagen/demo_generator.py` | 68 | DemoGenerator | `simulation/bimanual/datagen/demo_generator.py` | Keep package (split >200-line / multi-class files) |
| `simulation/bimanual/datagen/scripted_expert.py` | 78 | ScriptedExpert | `simulation/bimanual/datagen/scripted_expert.py` | Keep package (split >200-line / multi-class files) |
| `simulation/bimanual/ik_solver.py` | 62 | IKSolver | `simulation/bimanual/ik_solver.py` | Keep package (split >200-line / multi-class files) |
| `simulation/bimanual/scene_builder.py` | 63 | SceneBuilder | `simulation/bimanual/scene_builder.py` | Keep package (split >200-line / multi-class files) |
| `simulation/config/__init__.py` | 21 | — | `simulation/config/__init__.py` | Keep package (split >200-line / multi-class files) |
| `simulation/config/datagen_config.py` | 17 | DatagenConfig | `simulation/config/datagen_config.py` | Keep package (split >200-line / multi-class files) |
| `simulation/config/env_config.py` | 18 | EnvConfig | `simulation/config/env_config.py` | Keep package (split >200-line / multi-class files) |
| `simulation/config/eval_config.py` | 13 | EvalConfig | `simulation/config/eval_config.py` | Keep package (split >200-line / multi-class files) |
| `simulation/config/hale_sim_config.py` | 22 | HaleSimConfig | `simulation/config/hale_sim_config.py` | Keep package (split >200-line / multi-class files) |
| `simulation/config/mujoco_env_config.py` | 30 | EnvConfig | `simulation/config/mujoco_env_config.py` | Keep package (split >200-line / multi-class files) |
| `simulation/config/reward_config.py` | 23 | RewardConfig | `simulation/config/reward_config.py` | Keep package (split >200-line / multi-class files) |
| `simulation/config/scene_config.py` | 31 | SceneConfig | `simulation/config/scene_config.py` | Keep package (split >200-line / multi-class files) |
| `simulation/config/task_config.py` | 26 | TaskConfig | `simulation/config/task_config.py` | Keep package (split >200-line / multi-class files) |
| `simulation/mujoco/__init__.py` | 10 | — | `simulation/mujoco/__init__.py` | Keep package (split >200-line / multi-class files) |
| `simulation/mujoco/env_builder.py` | 24 | EnvBuilder | `simulation/mujoco/env_builder.py` | Keep package (split >200-line / multi-class files) |
| `simulation/mujoco/env_pool.py` | 68 | EnvPool | `simulation/mujoco/env_pool.py` | Keep package (split >200-line / multi-class files) |
| `simulation/mujoco/gymnasium_env_builder.py` | 39 | GymnasiumEnvBuilder | `simulation/mujoco/gymnasium_env_builder.py` | Keep package (split >200-line / multi-class files) |
| `simulation/mujoco/hale_sim/__init__.py` | 8 | — | `simulation/mujoco/hale_sim/__init__.py` | Keep package (split >200-line / multi-class files) |
| `simulation/mujoco/hale_sim/aloha_task_scene.py` | 85 | AlohaTaskScene | `simulation/mujoco/hale_sim/aloha_task_scene.py` | Keep package (split >200-line / multi-class files) |
| `simulation/mujoco/hale_sim/g1_task_scene.py` | 88 | G1TaskScene | `simulation/mujoco/hale_sim/g1_task_scene.py` | Keep package (split >200-line / multi-class files) |
| `simulation/mujoco/hale_sim/generator_modules.py` | 50 | GeneratorModules | `simulation/mujoco/hale_sim/generator_modules.py` | Keep package (split >200-line / multi-class files) |
| `simulation/mujoco/hale_sim/hale_sim_env.py` | 62 | HaleSimEnv | `simulation/mujoco/hale_sim/hale_sim_env.py` | Keep package (split >200-line / multi-class files) |
| `simulation/mujoco/hale_sim/task_scene.py` | 95 | TaskScene | `simulation/mujoco/hale_sim/task_scene.py` | Keep package (split >200-line / multi-class files) |
| `simulation/mujoco/hale_sim_env_builder.py` | 33 | HaleSimEnvBuilder | `simulation/mujoco/hale_sim_env_builder.py` | Keep package (split >200-line / multi-class files) |
| `simulation/mujoco/pool_step.py` | 31 | PoolStep | `simulation/mujoco/pool_step.py` | Keep package (split >200-line / multi-class files) |
| `simulation/mujoco/registry.py` | 8 | — | `simulation/mujoco/registry.py` | Keep package (split >200-line / multi-class files) |
| `simulation/mujoco/task_catalog.py` | 35 | TaskCatalog | `simulation/mujoco/task_catalog.py` | Keep package (split >200-line / multi-class files) |
| `simulation/tasks/__init__.py` | 17 | — | `simulation/tasks/__init__.py` | Keep package (split >200-line / multi-class files) |
| `simulation/tasks/hurdle_transfer_expert.py` | 11 | HurdleTransferExpert | `simulation/tasks/hurdle_transfer_expert.py` | Keep package (split >200-line / multi-class files) |
| `simulation/tasks/hurdle_transfer_task.py` | 74 | HurdleTransferTask | `simulation/tasks/hurdle_transfer_task.py` | Keep package (split >200-line / multi-class files) |
| `simulation/tasks/lift_expert.py` | 23 | LiftExpert | `simulation/tasks/lift_expert.py` | Keep package (split >200-line / multi-class files) |
| `simulation/tasks/lift_task.py` | 157 | LiftTask | `simulation/tasks/lift_task.py` | Keep package (split >200-line / multi-class files) |
| `simulation/tasks/manipulation_task.py` | 114 | ManipulationTask | `simulation/tasks/manipulation_task.py` | Keep package (split >200-line / multi-class files) |
| `simulation/tasks/sim_task_suite.py` | 139 | SimTaskSpec, SimTaskSuite | `simulation/tasks/sim_task_suite.py` | Keep package (split >200-line / multi-class files) |
| `simulation/tasks/transfer_task.py` | 34 | TransferTask | `simulation/tasks/transfer_task.py` | Keep package (split >200-line / multi-class files) |

### `training` (28 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `training/__init__.py` | 20 | — | `training/__init__.py` | Keep package (split >200-line / multi-class files) |
| `training/amp_precision.py` | 33 | — | `training/amp_precision.py` | Keep package (split >200-line / multi-class files) |
| `training/checkpoint_manager.py` | 196 | CheckpointManager | `training/checkpoint_manager.py` | Keep package (split >200-line / multi-class files) |
| `training/consistency_builder.py` | 108 | — | `training/consistency_builder.py` | Keep package (split >200-line / multi-class files) |
| `training/ddp_launcher.py` | 79 | DDPLauncher | `training/ddp_launcher.py` | Keep package (split >200-line / multi-class files) |
| `training/ddp_session.py` | 130 | DDPSession | `training/ddp_session.py` | Keep package (split >200-line / multi-class files) |
| `training/dual_system_step.py` | 27 | DualSystemTrainingStep | `training/dual_system_step.py` | Keep package (split >200-line / multi-class files) |
| `training/epoch_runner.py` | 267 | EpochRunnerConfig, EpochRunner | `training/epoch_runner.py` | Keep package (split >200-line / multi-class files) |
| `training/evaluator.py` | 136 | VLAEvaluator | `training/evaluator.py` | Keep package (split >200-line / multi-class files) |
| `training/flow_head_trainer.py` | 70 | FlowHeadTrainer | `training/flow_head_trainer.py` | Keep package (split >200-line / multi-class files) |
| `training/lean_trainer.py` | 563 | — | `training/lean_trainer.py` | Keep package (split >200-line / multi-class files) |
| `training/model_ema.py` | 86 | ModelEMA | `training/model_ema.py` | Keep package (split >200-line / multi-class files) |
| `training/model_factory.py` | 134 | ModelFactory | `training/model_factory.py` | Keep package (split >200-line / multi-class files) |
| `training/optimizers/__init__.py` | 17 | — | `training/optimizers/__init__.py` | Keep package (split >200-line / multi-class files) |
| `training/optimizers/muon_aux_adamw.py` | 349 | MuonWithAuxAdamW | `training/optimizers/muon_aux_adamw.py` | Keep package (split >200-line / multi-class files) |
| `training/optimizers/optimizer_factory.py` | 203 | OptimizerFactory | `training/optimizers/optimizer_factory.py` | Keep package (split >200-line / multi-class files) |
| `training/train_arg_parser.py` | 434 | — | `training/train_arg_parser.py` | Keep package (split >200-line / multi-class files) |
| `training/train_dataloaders.py` | 414 | — | `training/train_dataloaders.py` | Keep package (split >200-line / multi-class files) |
| `training/training_logger.py` | 246 | TrainingLogger | `training/training_logger.py` | Keep package (split >200-line / multi-class files) |
| `training/training_step/__init__.py` | 10 | — | `training/training_step/__init__.py` | Keep package (split >200-line / multi-class files) |
| `training/training_step/halo_vla_training_step.py` | 204 | HaloVLATrainingStep | `training/training_step/halo_vla_training_step.py` | Keep package (split >200-line / multi-class files) |
| `training/training_step/step_output.py` | 20 | StepOutput | `training/training_step/step_output.py` | Keep package (split >200-line / multi-class files) |
| `training/training_visualization.py` | 86 | — | `training/training_visualization.py` | Keep package (split >200-line / multi-class files) |
| `training/validation_split.py` | 39 | — | `training/validation_split.py` | Keep package (split >200-line / multi-class files) |
| `training/vita_head_trainer.py` | 72 | VitaHeadTrainer | `training/vita_head_trainer.py` | Keep package (split >200-line / multi-class files) |
| `training/vita_toy_evaluator.py` | 53 | VitaToyEvaluator | `training/vita_toy_evaluator.py` | Keep package (split >200-line / multi-class files) |
| `training/vita_toy_trainer.py` | 85 | VitaToyTrainer | `training/vita_toy_trainer.py` | Keep package (split >200-line / multi-class files) |
| `training/webdataset_cli.py` | 131 | WebDatasetCliOptions | `training/webdataset_cli.py` | Keep package (split >200-line / multi-class files) |

### `utils` (9 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `utils/__init__.py` | 4 | — | `core/__init__.py` | Merge exports into core/ |
| `utils/checkpoint_loader.py` | 79 | CheckpointLoader | `training/checkpoint_loader.py` | Move |
| `utils/gpu_utilization_monitor.py` | 364 | _PhaseAccumulator, GpuUtilizationMonitor | `logging_utils/gpu_utilization_monitor.py` | Move; split _PhaseAccumulator |
| `utils/legacy_state_names.py` | 34 | — | `core/legacy_state_names.py` | Move |
| `utils/lora_checkpoint.py` | 242 | LoRACheckpoint | `training/lora_checkpoint.py` | Move |
| `utils/param_count.py` | 74 | — | `metrics/diagnostics/param_count.py` | Move |
| `utils/smoke_run_summary.py` | 256 | StageMetricSummary, SmokeRunSummary | `evaluation/smoke_run_summary.py` | Move; split StageMetricSummary |
| `utils/warm_start_loader.py` | 206 | WarmStartLoader | `training/warm_start_loader.py` | Move |
| `utils/warm_start_report.py` | 16 | WarmStartReport | `training/warm_start_report.py` | Move |

### `visualization` (79 files)

| Old path | Lines | Classes | New path | Notes |
|---|---:|---|---|---|
| `visualization/__init__.py` | 1 | — | `visualization/__init__.py` | Keep package (split >200-line / multi-class files) |
| `visualization/attention_rollout_video.py` | 398 | AttentionRolloutVideo | `visualization/attention_rollout_video.py` | Keep package (split >200-line / multi-class files) |
| `visualization/depth_action_tensorboard.py` | 586 | DepthActionTensorBoardLogger | `visualization/depth_action_tensorboard.py` | Keep package (split >200-line / multi-class files) |
| `visualization/encoder_attention_visualizer.py` | 100 | EncoderAttentionVisualizer | `visualization/encoder_attention_visualizer.py` | Keep package (split >200-line / multi-class files) |
| `visualization/epoch_visualizer.py` | 1633 | EpochVisualizer | `visualization/epoch_visualizer.py` | Keep package (split >200-line / multi-class files) |
| `visualization/geometrystudy/__init__.py` | 3 | — | `visualization/geometrystudy/__init__.py` | Keep package (split >200-line / multi-class files) |
| `visualization/geometrystudy/geometry_scorer.py` | 51 | GeometryScorer | `visualization/geometrystudy/geometry_scorer.py` | Keep package (split >200-line / multi-class files) |
| `visualization/meanflow/__init__.py` | 1 | — | `visualization/meanflow/__init__.py` | Keep package (split >200-line / multi-class files) |
| `visualization/meanflow/frame_scene.py` | 76 | FrameScene | `visualization/meanflow/frame_scene.py` | Keep package (split >200-line / multi-class files) |
| `visualization/meanflow/idea_scene.py` | 84 | IdeaScene | `visualization/meanflow/idea_scene.py` | Keep package (split >200-line / multi-class files) |
| `visualization/meanflow/meanflow_film.py` | 26 | MeanFlowFilm | `visualization/meanflow/meanflow_film.py` | Keep package (split >200-line / multi-class files) |
| `visualization/meanflow/plane.py` | 35 | Plane | `visualization/meanflow/plane.py` | Keep package (split >200-line / multi-class files) |
| `visualization/meanflow/race_scene.py` | 77 | RaceScene | `visualization/meanflow/race_scene.py` | Keep package (split >200-line / multi-class files) |
| `visualization/meanflow/recipe_scene.py` | 47 | RecipeScene | `visualization/meanflow/recipe_scene.py` | Keep package (split >200-line / multi-class files) |
| `visualization/meanflow/ring_of_blobs.py` | 32 | RingOfBlobs | `visualization/meanflow/ring_of_blobs.py` | Keep package (split >200-line / multi-class files) |
| `visualization/meanflow/toy_flows.py` | 70 | ToyFlows | `visualization/meanflow/toy_flows.py` | Keep package (split >200-line / multi-class files) |
| `visualization/meanflow/toy_velocity_net.py` | 35 | ToyVelocityNet | `visualization/meanflow/toy_velocity_net.py` | Keep package (split >200-line / multi-class files) |
| `visualization/rollout/__init__.py` | 23 | — | `visualization/rollout/__init__.py` | Keep package (split >200-line / multi-class files) |
| `visualization/rollout/action_curve_view.py` | 71 | ActionCurveView | `visualization/rollout/action_curve_view.py` | Keep package (split >200-line / multi-class files) |
| `visualization/rollout/episode_recorder.py` | 76 | EpisodeRecorder | `visualization/rollout/episode_recorder.py` | Keep package (split >200-line / multi-class files) |
| `visualization/rollout/episode_recording.py` | 41 | EpisodeRecording | `visualization/rollout/episode_recording.py` | Keep package (split >200-line / multi-class files) |
| `visualization/rollout/frame_stage.py` | 108 | FrameStage | `visualization/rollout/frame_stage.py` | Keep package (split >200-line / multi-class files) |
| `visualization/rollout/future_imaginer.py` | 61 | FutureImaginer | `visualization/rollout/future_imaginer.py` | Keep package (split >200-line / multi-class files) |
| `visualization/rollout/hand_path_view.py` | 156 | HandPathView | `visualization/rollout/hand_path_view.py` | Keep package (split >200-line / multi-class files) |
| `visualization/rollout/lerobot_action_plot.py` | 297 | LeRobotActionChunkPlot | `visualization/rollout/lerobot_action_plot.py` | Keep package (split >200-line / multi-class files) |
| `visualization/rollout/model_view_film.py` | 233 | ModelViewFilm | `visualization/rollout/model_view_film.py` | Keep package (split >200-line / multi-class files) |
| `visualization/rollout/panel.py` | 67 | Panel | `visualization/rollout/panel.py` | Keep package (split >200-line / multi-class files) |
| `visualization/rollout/replan.py` | 32 | Replan | `visualization/rollout/replan.py` | Keep package (split >200-line / multi-class files) |
| `visualization/rollout/run_label.py` | 30 | RunLabel | `visualization/rollout/run_label.py` | Keep package (split >200-line / multi-class files) |
| `visualization/rollout/scene_camera.py` | 34 | SceneCamera | `visualization/rollout/scene_camera.py` | Keep package (split >200-line / multi-class files) |
| `visualization/rollout/stage_progression_film.py` | 143 | StageProgressionFilm | `visualization/rollout/stage_progression_film.py` | Keep package (split >200-line / multi-class files) |
| `visualization/rollout/task_film.py` | 162 | TaskFilm | `visualization/rollout/task_film.py` | Keep package (split >200-line / multi-class files) |
| `visualization/rollout/world_model_action_film.py` | 341 | WorldModelActionFilm | `visualization/rollout/world_model_action_film.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/__init__.py` | 1 | — | `visualization/showcase/__init__.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/architecture_episode_builder.py` | 250 | ArchitectureEpisodeBuilder | `visualization/showcase/architecture_episode_builder.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/architecture_film.py` | 104 | ArchitectureFilm | `visualization/showcase/architecture_film.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/canvas.py` | 120 | Canvas | `visualization/showcase/canvas.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/decoder_block.py` | 112 | DecoderBlock | `visualization/showcase/decoder_block.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/decoder_info.py` | 161 | DecoderInfo | `visualization/showcase/decoder_info.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/encoder_column.py` | 38 | EncoderColumn | `visualization/showcase/encoder_column.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/episode.py` | 34 | Episode | `visualization/showcase/episode.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/film_writer.py` | 106 | FilmWriter | `visualization/showcase/film_writer.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/fonts.py` | 17 | — | `visualization/showcase/fonts.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/frame_sampler.py` | 207 | — | `visualization/showcase/frame_sampler.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/frame_state.py` | 42 | FrameState | `visualization/showcase/frame_state.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/head_column.py` | 84 | HeadColumn | `visualization/showcase/head_column.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/image_conversion.py` | 39 | — | `visualization/showcase/image_conversion.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/language_panel.py` | 44 | LanguagePanel | `visualization/showcase/language_panel.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/model_box.py` | 41 | ModelBox | `visualization/showcase/model_box.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/observation_column.py` | 100 | ObservationColumn | `visualization/showcase/observation_column.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/outcome_column.py` | 105 | OutcomeColumn | `visualization/showcase/outcome_column.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/palette.py` | 42 | Signal | `visualization/showcase/palette.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/prediction.py` | 50 | ShowcasePrediction | `visualization/showcase/prediction.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/prediction_collector.py` | 170 | PredictionCollector | `visualization/showcase/prediction_collector.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/quadrant_film.py` | 268 | BatchQuadrantFilm | `visualization/showcase/quadrant_film.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/timeline_bar.py` | 100 | TimelineBar | `visualization/showcase/timeline_bar.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/token_layout.py` | 33 | TokenLayout | `visualization/showcase/token_layout.py` | Keep package (split >200-line / multi-class files) |
| `visualization/showcase/wiring.py` | 88 | Wiring | `visualization/showcase/wiring.py` | Keep package (split >200-line / multi-class files) |
| `visualization/stepcompare/__init__.py` | 1 | — | `visualization/stepcompare/__init__.py` | Keep package (split >200-line / multi-class files) |
| `visualization/stepcompare/frame_step_sampler.py` | 34 | FrameStepSampler | `visualization/stepcompare/frame_step_sampler.py` | Keep package (split >200-line / multi-class files) |
| `visualization/stepcompare/image_metrics.py` | 20 | ImageMetrics | `visualization/stepcompare/image_metrics.py` | Keep package (split >200-line / multi-class files) |
| `visualization/stepcompare/step_sweep.py` | 45 | StepSweep | `visualization/stepcompare/step_sweep.py` | Keep package (split >200-line / multi-class files) |
| `visualization/stepcompare/step_sweep_collector.py` | 90 | StepSweepCollector | `visualization/stepcompare/step_sweep_collector.py` | Keep package (split >200-line / multi-class files) |
| `visualization/stepcompare/sweep_scene.py` | 118 | SweepScene | `visualization/stepcompare/sweep_scene.py` | Keep package (split >200-line / multi-class files) |
| `visualization/stepstudy/__init__.py` | 1 | — | `visualization/stepstudy/__init__.py` | Keep package (split >200-line / multi-class files) |
| `visualization/stepstudy/model_conditioner.py` | 50 | ModelConditioner | `visualization/stepstudy/model_conditioner.py` | Keep package (split >200-line / multi-class files) |
| `visualization/stepstudy/step_study_runner.py` | 66 | StepStudyRunner | `visualization/stepstudy/step_study_runner.py` | Keep package (split >200-line / multi-class files) |
| `visualization/stepstudy/study_arm.py` | 26 | StudyArm | `visualization/stepstudy/study_arm.py` | Keep package (split >200-line / multi-class files) |
| `visualization/stepstudy/study_chart.py` | 43 | StudyChart | `visualization/stepstudy/study_chart.py` | Keep package (split >200-line / multi-class files) |
| `visualization/stepstudy/study_result.py` | 66 | StudyResult | `visualization/stepstudy/study_result.py` | Keep package (split >200-line / multi-class files) |
| `visualization/text_generation.py` | 77 | — | `visualization/text_generation.py` | Keep package (split >200-line / multi-class files) |
| `visualization/tpv_3d_renderer.py` | 176 | Tpv3DRenderer | `visualization/tpv_3d_renderer.py` | Keep package (split >200-line / multi-class files) |
| `visualization/tpv_feature_analyzer.py` | 239 | TpvFeatureAnalyzer | `visualization/tpv_feature_analyzer.py` | Keep package (split >200-line / multi-class files) |
| `visualization/tpv_tensorboard.py` | 169 | TpvTensorBoardLogger | `visualization/tpv_tensorboard.py` | Keep package (split >200-line / multi-class files) |
| `visualization/vlm_ppo/__init__.py` | 8 | — | `visualization/vlm_ppo/__init__.py` | Keep package (split >200-line / multi-class files) |
| `visualization/vlm_ppo/fidelity_plot.py` | 34 | FidelityPlot | `visualization/vlm_ppo/fidelity_plot.py` | Keep package (split >200-line / multi-class files) |
| `visualization/vlm_ppo/quadrant_film.py` | 192 | QuadrantFilm | `visualization/vlm_ppo/quadrant_film.py` | Keep package (split >200-line / multi-class files) |
| `visualization/vlm_ppo/reward_film.py` | 68 | RewardFilm | `visualization/vlm_ppo/reward_film.py` | Keep package (split >200-line / multi-class files) |
| `visualization/vlm_ppo/training_plot.py` | 47 | TrainingPlot | `visualization/vlm_ppo/training_plot.py` | Keep package (split >200-line / multi-class files) |
