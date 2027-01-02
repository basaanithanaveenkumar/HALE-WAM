# HALE-WAM Refactor Map (Helion Structure Alignment)

Branch: `refactor/helion-structure`
Reference layout: `/home/ha/Music/test/Helion` + `CLAUDE.md` Sections 1–11.

## Spec Summary
1. **What:** Behavior-preserving structural refactor aligning HALE-WAM (`Navik_VLA`) with Helion's production package layout, Section 9 core contract primitives, programmatic commercial licensing gate, repo production docs/hooks, and 1-class-per-file modularity across all multi-class files and top monoliths (`>400` lines).
2. **Who:** HALE-WAM maintainers and multi-agent Coding/Test/Review workflows.
3. **What it is NOT:** Does not rename `Navik_VLA` or `hale-wam-*` CLIs, does not alter any `state_dict` checkpoint key (`1,262` `NavikVLM` keys verified identical), does not alter WebDataset manifests/fingerprints, and does not migrate standalone YAML configs until a single Section 9 prototype is approved.
4. **Done criteria:** Pre/post fixed-seed baseline matches bit-for-bit, 0 multi-class files remain, all new core/licensing modules tested by stub-only `Gemini Neon (Low)`, `pytest`/`ruff` green, and `Gemini Hydrogen (Medium)` `SIGN-OFF: APPROVED`.
5. **Features:** Merged agent rules (`AGENTS.md`, `GEMINI.md`, `CLAUDE.md`), `NOTICE.md`, `MODEL_CARD.md`, `.githooks/pre-commit`, `configs/data/license_policy.yaml`, `core/{errors,ports,nodes,interfaces}/`, `data/licensing/`, `training/{checkpointing,engine,schedules}/`, and clean single-class decompositions of top monoliths.

---

## 1. Agent Rules & Repo-Level Infrastructure

| Old / Status | New Path | Summary |
|---|---|---|
| `AGENTS.md` | `AGENTS.md` (`3.8 KB`) | Merged Helion one-question-at-a-time SDD, 3-model subagent assignment, 1-branch/1-PR workflow, README Style Guide, Commercial Licensing Policy |
| `GEMINI.md` | `GEMINI.md` (`9.5 KB`) | Synced always-on Antigravity spec (`< 24 KB` cap) |
| `CLAUDE.md` | `CLAUDE.md` (`48.2 KB`) | Full upstream spec including Section 9.3 sequential model definition (`stack`/`loop`/`operation_order`/`input_injection`) |
| *(new)* | `NOTICE.md` | Commercial-permissive dataset & submodule attributions |
| *(new)* | `MODEL_CARD.md` | Hugging Face model card for `naveenkumarbasaanitha/hale-wam-checkpoints` |
| *(new)* | `.githooks/pre-commit` | Executable pre-commit hook running `ruff` + `pytest` |
| *(new)* | `configs/data/license_policy.yaml` | Strict commercial permissive license allowlist/denylist YAML |

---

## 2. Section 9 Core Contracts (`src/Navik_VLA/core/`)

Legacy `src/Navik_VLA/core/exceptions/` and `src/Navik_VLA/core/base_metric.py` are deliberately kept intact for Section 8 backward compatibility.

| Subpackage | File → Class | Role |
|---|---|---|
| `core/errors/` | `node_error.py` → `NodeError` | Base exception for all Section 9 graph/port/license errors |
| `core/errors/` | `config_schema_error.py` → `ConfigSchemaError` | Invalid/unknown/misspelled config keys |
| `core/errors/` | `unknown_type_error.py` → `UnknownTypeError` | Unregistered node type |
| `core/errors/` | `duplicate_name_error.py` → `DuplicateNameError` | Duplicate registry or node definition |
| `core/errors/` | `hierarchy_error.py` → `HierarchyError` | Layer/block/model hierarchy violation |
| `core/errors/` | `missing_input_error.py` → `MissingInputError` | Missing required port input |
| `core/errors/` | `unexpected_input_error.py` → `UnexpectedInputError` | Undeclared input passed to node |
| `core/errors/` | `unknown_reference_error.py` → `UnknownReferenceError` | Bad node/port reference |
| `core/errors/` | `cycle_error.py` → `CycleError` | Cyclic dependency in node graph |
| `core/errors/` | `shape_mismatch_error.py` → `ShapeMismatchError` | Port rank/dimension mismatch |
| `core/errors/` | `dtype_mismatch_error.py` → `DTypeMismatchError` | Port dtype family mismatch |
| `core/errors/` | `output_contract_error.py` → `OutputContractError` | Output keys/tuple arity mismatch |
| `core/errors/` | `license_violation_error.py` → `LicenseViolationError` | Non-commercial/disallowed dataset license |
| `core/ports/` | `port_spec.py` → `PortSpec` | Frozen port contract declaration |
| `core/ports/` | `port_validator.py` → `PortValidator` | Static & zero-sync forward-hook shape/dtype validator |
| `core/nodes/` | `graph_validator.py` → `GraphValidator` | Static graph hierarchy, port, ref, cycle & stack/loop validator |
| `core/nodes/` | `graph_module.py` → `GraphModule` | Section 9 block/model executor preserving checkpoint keys |
| `core/nodes/` | `sequential_model_expander.py` → `SequentialModelExpander` | Expands `sequence:` + `stack`/`loop` YAML specs |
| `core/interfaces/` | `metric.py` → `Metric` / `RoboticsMetricBase` | Clean interface re-export |

---

## 3. Commercial Licensing Gate (`src/Navik_VLA/data/licensing/`)

| File → Class | Role |
|---|---|
| `src/Navik_VLA/data/licensing/license_policy.py` → `LicensePolicy` | Loads `configs/data/license_policy.yaml`, validates commercial allowlist, raises `LicenseViolationError` |
| `src/Navik_VLA/data/licensing/license_filter.py` → `LicenseFilter` | Per-record permissive license filter for streaming/mixed corpora |

---

## 4. Multi-Class Splits (1 Class Per File)

| Old File & Classes | New Paths & Classes | Compatibility |
|---|---|---|
| `evaluation/smoke_run_summary.py` (`StageMetricSummary`, `SmokeRunSummary`) | `evaluation/stage_metric_summary.py` (`StageMetricSummary`), `evaluation/smoke_run_summary.py` (`SmokeRunSummary`) | Re-exported in `smoke_run_summary.py` & `evaluation/__init__.py` |
| `simulation/tasks/sim_task_suite.py` (`SimTaskSpec`, `SimTaskSuite`) | `simulation/tasks/sim_task_spec.py` (`SimTaskSpec`), `simulation/tasks/sim_task_suite.py` (`SimTaskSuite`) | Re-exported in `sim_task_suite.py` & `simulation/tasks/__init__.py` |
| `training/epoch_runner.py` (`EpochRunnerConfig`, `EpochRunner`) | `training/epoch_runner_config.py` (`EpochRunnerConfig`), `training/engine/temporal_curriculum_slicer.py` (`TemporalCurriculumSlicer`), `training/epoch_runner.py` (`EpochRunner`) | Re-exported in `epoch_runner.py` & `training/engine/__init__.py` |
| `data/datasets/simulation_bc_dataset.py` (`_SimCameraTrack`, `_SimEpisode`, `SimulationBCDataset`) | `sim_camera_track.py` (`SimCameraTrack`), `sim_episode.py` (`SimEpisode`), `sim_bc_episode_collector.py`, `sim_bc_geometry_packer.py`, `sim_bc_sample_builder.py`, `simulation_bc_dataset.py` (`SimulationBCDataset`, 196L) | Exact `SimulationBCDataset` API preserved |

---

## 5. Top Monolith Decompositions & `training/` Subpackages

| Old Monolith (Lines) | New Modular Structure (1 Class/File) | Key Invariants Preserved |
|---|---|---|
| `nn/models/navik_vla/navik_vlm.py` (`796L` → `170L`) | `navik_vlm_decoder_init_mixin.py`, `navik_vlm_vision_mixin.py`, `navik_vlm_sequence_mixin.py` | All `1,262` `state_dict` keys & fixed-seed forward outputs identical |
| `nn/models/visual_prediction/rgb_frame_predictor.py` (`1559L` → `95L`) | `rgb_predictor_init_mixin.py`, `rgb_predictor_conditioning_mixin.py`, `rgb_predictor_geometry_mixin.py`, `rgb_predictor_loss_mixin.py`, `rgb_predictor_sampling_mixin.py` | Exact RNG init order, submodule names, and MeanFlow sampling |
| `data/datasets/hf_streaming/egocentric_dataset.py` (`997L` → `195L`) | `egocentric_metadata_mixin.py`, `egocentric_media_mixin.py`, `egocentric_window_mixin.py` | Sample keys & WebDataset fingerprints unchanged |
| `data/datasets/eo_dataset/eo_dataset.py` (`525L` → `175L`) | `eo_sample_assembler.py` (`EOSampleAssemblerMixin`) | Public API & tokens unchanged |
| `data/datasets/droid_dataset/droid_dataset.py` (`479L` → `205L`) | `droid_episode_reader.py` (`DroidEpisodeReaderMixin`) | Public API & episode indexing unchanged |
| `training/lean_trainer.py` (`605L` → `195L`) | `training/checkpointing/`, `training/engine/` (`training_dataloader_builder.py`, `training_setup_builder.py`, `training_summary_writer.py`), `training/schedules/` | Legacy top-level `Navik_VLA.training.*` imports + new Helion subpackages both work |
| `training/train_arg_parser.py` (`437L` → `47L`) | `training/engine/{model,data,training}_arg_group.py` | Exact CLI flags & defaults |
| `training/train_dataloaders.py` (`419L` → `57L`) | `training/engine/{local,streaming}_dataloader_builder.py` | Exact registry keys & loaders |
| `visualization/epoch_visualizer.py` (`1810L` → `195L`) | `visualization/epoch/{epoch_scene_querier,epoch_recording_builder,epoch_rollout_renderer,epoch_diagnostics_renderer,epoch_bimanual_renderer,epoch_rl_vis_loader,epoch_rl_rollout_renderer}.py` | Exact `EpochVisualizer` API & default GIF/MP4 outputs |
| `visualization/depth_action_tensorboard.py` (`586L` → `148L`) | `visualization/epoch/{depth_figure_plotter,depth_action_static_logger,depth_action_moving_logger}.py` | Exact TensorBoard scalar & image tags |

---

## 6. Deliberately Kept / Reported Without Silent Deletion (Section 3 & 8)
- `src/Navik_VLA/data/datasets/airoa_moma_dataset/airoa_moma_dataset.py` (`312L`): pre-existing legacy loader for non-commercial dataset; **not** enabled in any default mix and **not** silently deleted (reported per Section 3).
- `src/Navik_VLA/core/config/model_config.py` (`413L`) and `src/Navik_VLA/rl/pipelines/vlm_ppo_pipeline.py` (`381L`): kept stable in this pass so Task 1 (`[1]`–`[13]`) rebases cleanly onto `VlmPpoPipeline` without merge friction.
- Legacy `tests/ai_generated/` and `tests/unit/` suites: kept intact alongside mirrored `tests/<pkg>/test_<module>.py` so zero test coverage is lost.
