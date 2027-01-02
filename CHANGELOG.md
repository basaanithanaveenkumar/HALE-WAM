# Changelog

## [Unreleased] - LFM3 backbones, spatial lifting and streaming datasets

### Added
- `rl/vlm_ppo/`: PPO with plug-and-play VLM reward judges (`VLM_MODELS` defaulting to `LiquidAI/LFM3-VL-2B` alongside `qwen3-vl-2b`, `qwen2.5-vl-3b`, `smolvlm2-500m`), `hale-wam-vlm-ppo`, `docs/vlm_ppo.md`, and `project-page/blog/ppo-vlm-reward/`.
- Redesigned topic-based blog index (`project-page/blog/index.html`) + new posts (`vita-wam`, `meanflow`, `alignment-depth-language-action`, `vision-backbones-and-lifting`, `lfm3-backbones-lora`, `lfm3-omni`, `streaming-robot-datasets`, `ppo-vlm-reward`) and updated `docs/blog/README.md`.
- Per-robot streaming Hub datasets (`naveenkumarbasaanitha/hale-wam-aloha`, `naveenkumarbasaanitha/hale-wam-g1`, `naveenkumarbasaanitha/hale-wam-droid`) with `pretrain`/`midtrain`/`finetune` splits, `hf_stream` dataloader & configs (`aloha_{pretrain,midtrain,finetune}.yaml`, `g1_{pretrain,midtrain,finetune}.yaml`), and `lfm3-1.7b-base` default in `configs/base.yaml`.
- `models/llm_registry.py`: registers `lfm3-1.7b` (recommended default text backbone), `lfm3-1.7b-base` and `lfm3-omni-2b` in HaleBlocks' LLM registry, with `trust_remote_code` selected automatically for these repos.
- `models/omni/lfm3_omni_decoder.py`: `LiquidAI/LFM3-Omni-2B` as a whole vision + projector + decoder backbone. `llm_backbone: lfm3-omni-2b` builds no separate encoder; `model.llm.omni_allow_lifting_before_projector: true` inserts the spatial lifter between the vision tower and `multi_modal_projector`. Measured smoke: encode `(1, 4, 2048)` at 64 px, hidden 2048, logits `(1, 3, 125044)`.
- `nn/lifting/`: `SpatialLifter` wrapping Halos-lift lifters (`simple_bev`, `mlp_view`, `depth_warp`, `lift_splat`, `bevformer`, `tpvformer`, `tiim`, `alpamayo`), a canonical pinhole rig, and `LiftingMetrics` (`pre_norm`, `norm_ratio`, `effective_rank`, `token_cosine_sim`, ...).
- `config/sections/vision/lifting_config.py` and a `model.vision.lifting` block in `configs/base.yaml`; `docs/lifting.md`.
- `models/vision_encoders/timm_vision_encoder.py`: FastViT, ConvNeXt and EVA-02 with 2D feature maps (`pip install -e '.[spatial]'`); `siglip2`, `dinov2_small/base` and `internvit_300m` HF towers; `forward_spatial()` / `encode_spatial_features()` for every encoder.
- `dataloader/hf_streaming/` and `data_gen/streaming_builder.py`: per-robot Parquet streaming datasets (frame JPEG + state + action + task, 60/25/15 pretrain/midtrain/finetune) and `examples/publish_robot_datasets.py`.
- `configs/examples/llm_lfm3_1_7b.yaml`, `configs/examples/llm_lfm3_omni_2b.yaml`, `configs/examples/lifting_fastvit_depth_warp.yaml`.
- `docs/omni_backbone.md`, `docs/lifting.md`, and a per-robot streaming section in `docs/hf_dataset.md`.

### Changed
- `models/navik_vla/navik_vlm.py`: optional lifting between encoder and projector, Omni backbone branch, lift metrics exposed as `last_lifting_metrics`.
- `training/training_logger.py`: `lifting/*` keys keep their prefix instead of becoming `loss/lifting/*`.
- `config/tokens.py`: universal special-token registration (`register_universal_special_tokens`, `sync_config_token_ids`) so any tokenizer gets the VLA + discrete action tokens.
- `action_tokens/action_token_vocab.py`: `ActionTokenVocab.for_tokenizer()` resolves the token ids per tokenizer instead of assuming the cosmo2 layout.
- `models/language_decoder.py`: registers the universal tokens (including `<act_k>`) before fine-tuning.
- `vision_encoder` names are no longer limited to `vit`/`siglip`/`clip` in the docs, CLI help or config comments; any registered encoder is accepted.

### Fixed
- `StreamingRobotDataset` loaded `split="pretrain"` directly, but `datasets` collapsed `data/pretrain-*.parquet` into a single `train` split and raised `Bad split: pretrain`. It now names the shards per stage (`data_files={"pretrain": "data/pretrain-*.parquet"}`), verified streaming both repos cold.

## [Unreleased] - LoRA on any LLM and plug-and-play vision encoders

### Added
- `examples/llm_lora_demo.py`: builds one VLA with a pretrained LLM four ways (frozen / LoRA + embeddings / LoRA with frozen embeddings / full) and prints trainable counts and one forward pass. Measured on SmolLM2-135M with `r=16`: 33.20M language parameters train with LoRA + embeddings (adapters + four new token rows + LM head), 4.88M with the embeddings frozen, against 134.5M for the whole LLM.
- `examples/vision_encoder_plugin.py`: registers a fourth vision encoder from outside the package (`vit-in21k`, `google/vit-base-patch16-224-in21k`) and runs it inside the full VLA, with token width and count measured by the factory (768 wide, 197 tokens, 86.4M frozen parameters).
- `docs/llm_backbone.md`: what LoRA trains and what it costs, the three fine-tuning rows with measured numbers, and how to register a new `LLMBackboneSpec`.
- `docs/vision_encoders_and_validation.md`: measured encoder table (vit / siglip / clip) and a worked example of adding one through `VISION_ENCODERS`.

### Changed
- `vision_encoder` is no longer restricted to `vit` / `siglip` / `clip` in `NavikVLMConfig`, the `--vision_encoder` CLI choices or `VisionConfig`. Any name registered in `models/vision_encoders/vision_encoder_registry.py` is accepted, and the factory raises with the list of registered names for an unknown one.

## [Unreleased] - depth-action consistency

### Added
- `model.world_model.consistency` (`--consistency_enabled`, ...): a loss that makes the predicted future depth and the predicted action chunk describe the same movement, for every camera. Moving cameras (wrist, G1 head) use an exact depth warp with a consensus mask; static cameras use arm points placed by forward kinematics. Warm-up and ramp, flow-time scaling, a tolerance for the commanded-versus-realized gap, depth detached by default (`models/consistency`, `docs/depth_action_consistency.md`).
- `models/kinematics`: differentiable forward kinematics and camera rigs read from a MuJoCo model, checked against MuJoCo to 1e-15; the tree is saved with the data so training does not need MuJoCo.
- `hale-wam-sim-replay`: rebuilds generated ALOHA/G1 episodes with every camera, exact metric depth, camera poses, kinematics and per-frame gravity offsets (`geometry_teacher: sim`).
- `hale-wam-consistency-dry-run`: the loss on true depth with realized and commanded motion, per camera.
- Several cameras in one model: `data.droid.cameras`, `world_model.num_cameras` (frames stacked camera-major, one world-video query per camera and frame, each camera anchored on its own last frame); needs targets without RGB.
- `configs/aloha_consistency_wrist.yaml`, `configs/aloha_consistency_multicam.yaml`, `examples/depth_action_consistency_demo.py`, blog post `project-page/blog/depth-action-consistency/` and a blog index.

### Changed
- `--droid_camera` accepts any camera key (it was limited to three DROID cameras);  `FlowActionHeadMixin.compute_flow_loss(..., return_estimate=True)` also returns the clean action estimate.

## [Unreleased] - depth and normals by default, sharp labels

### Changed
- The world model predicts **depth and normals by default** (`model.world_model.targets: [depth, normal]`, `--world_model_targets`); RGB only when listed. Replaces `world_model.geometry`. Without RGB every predicted frame is conditioned on the last observed camera frame. Configs on data without labels (`base.yaml` and everything inheriting it, language dreaming, the RGB step-study baselines, MoT and the ALOHA/G1 behaviour-cloning configs) set `targets: [rgb]` explicitly; `droid_one_episode.yaml` uses the new default. Old checkpoints load with the targets they were trained on.
- Default teacher is now **Depth Anything 3** (`da3`, Apache-2.0): metric depth from DA3Metric-Large with the focal length from DA3-Base, run at 2x and shrunk with an edge-preserving median pick; normals from the depth with edge-aware differences. `moge2` remains, with a licence warning (its weights are CC BY-NC-SA 4.0) and a fallback to a cached copy, since Hugging Face no longer serves the file.

### Added
- `data.droid.geometry_teacher`, `geometry_tile_scale` (Depth-Pro-style zoomed tiles, off by default), `data_gen/geometry/` (normals from depth, edge-preserving downsampling), `data_gen/benchmark/` and `hale-wam-teacher-benchmark` (teachers scored against simulator depth), `metrics/geometry/` (boundary F1 for depth and normals).
- `MultiScaleDerivativeLoss`: first and second derivatives of depth and first derivatives of normals over 4 scales (`depth_multiscale_weight`, `normal_multiscale_weight`, `multiscale_levels`).
- Submodules `ext_pkgs/Depth-Anything-3`, `MoGe`, `utils3d`, `mujoco_menagerie`, pinned.
- Project page blog post `blog/sharp-geometry/`, with interactive figures and real outputs (`project-page/tools/make_geometry_blog_figures.py`).

## [Unreleased] - depth and normal world-model targets

### Added
- `data_gen`: a teacher registry (`GEOMETRY_TEACHERS`, MoGe-2 as `moge2`; MIT, runs on CUDA, Apple GPU and CPU) and `GeometryCache`, which labels every video with metric depth, normals and a validity mask once, on the frames the model trains on.
- `world_model.geometry: true` (default off): the DiT flows seven channels together (RGB, log-depth, normals) with RGB as the auxiliary; `GeometryLoss` adds masked depth L1 and gradient, normal cosine and depth-normal consistency. `predict_visual_future` then also returns `depth` (metres) and `normal`.
- `data.droid.geometry_cache_dir`: labels are generated automatically when training starts if missing.
- `configs/droid_one_episode_geometry.yaml`, `docs/geometry_targets.md`.

## [Unreleased] - flow matching against MeanFlow

### Added
- `visualization/stepcompare` and `hale-wam-step-compare`: the same noise sampled by flow matching and by MeanFlow at 1 to 32 ODE steps from a checkpoint's frame predictor, as a grid, a closeness curve and a GIF/MP4 (`docs/step_compare.md`).
- `visualization/stepstudy` and `hale-wam-step-study`: two models trained differently (`configs/droid_one_episode_flow_matching.yaml`, `configs/droid_one_episode_meanflow.yaml`) compared by score against ODE steps (`docs/step_study.md`).
- `hale-wam-train --seed`: seeds torch before the model is built, so two runs start from the same weights and data order (off by default).

## [Unreleased] - behaviour cloning on ALOHA and G1 demonstrations

### Added
- `data.droid.normalize`, `frame_cache_dir`, `all_moments` (off by default): per-joint scaling, decoded frames on disk, and the first and last moments of every episode.
- `inference/rollout` and `hale-wam-rollout`: closed-loop success rate per task in the MuJoCo scenes that produced the data.
- `configs/aloha_bimanual_bc.yaml`, `configs/g1_humanoid_bc.yaml`, `docs/behaviour_cloning.md`.

## [Unreleased] - VITA flow matching

### Added
- `nn/vita`, `models/vita`: the action path of VITA-WAM (Q-Former source, action autoencoder, single-token action transformer, flow with Flow Latent Alignment), following ucd-dare/VITA-WAM at `63b1396`.
- `hale-wam-vita-toy` with `configs/vita/*.yaml`: trains and scores it on a made-up dot-reaching task on a laptop CPU. It is not part of the HALE-WAM policy and has no video loss.
- `hale-wam-droid-compare` (`benchmark/`, `configs/droid_compare.yaml`): speed and accuracy of finished DROID runs, and a VITA action head on a frozen model with three controls; results in `docs/droid_comparison.md`.
- `docs/vita_wam_walkthrough.md`: beginner walkthrough, paper-versus-code notes and replication guide.
- `tests/ai_generated/`: unit tests, a short training smoke run, and parity tests against a local VITA-WAM checkout (`VITA_UPSTREAM`).

## [Unreleased] - action head and training GIF fixes

### Added
- Hale-NeuralLens as a git submodule in `ext_pkgs/Hale-NeuralLens` (draws the model linked to its code); README rewritten with a hero section, a "Dream the language" section and a NeuralLens screenshot (`assets/hale_wam_neurallens.png`).
- Language dreaming (`--dataset language`, `configs/language_dream*.yaml`, `hale-wam-dream`, `docs/language_dream.md`): a text dataset (TinyStories by default, optionally streamed) read as ordinary tokens, while the MeanFlow world model predicts the next chunks as pictures of the words typed on white.
- Technical report page (`project-page/report/`): architecture, the action head's data prediction, MeanFlow and the one-episode DROID experiment, with interactive figures. Parameter count corrected to 175.8M (DiT 43.0M) in the banner and docs.
- Project page, MeanFlow demo: noise turns into a handwritten 2 from MNIST instead of abstract paths; the slider changes the step count and each panel reports how far the dots miss the mug.
- Project banner (`assets/hale_wam_banner.png`, 5200 x 3940) at the top of the README and as the page's link preview; project page section "Inside the network" with the Hale-NeuralLens diagram of the model.
- README and project page: the animation is now a full-size lossless WebP (`hale-wam-showcase --webp`) from the final checkpoint, replacing the grainy 1100 px GIF.
- `hale-wam-meanflow-film`: an animation explaining MeanFlow (a 2-D toy trained with the repo's `MeanFlow` class, the training steps, and optionally sampling paths of a checkpoint).
- Mixture of Transformers decoder (`nn/mot`, `model.mot.enabled`, off by default); see `docs/mixture_of_transformers.md`.

### Removed
- `hale-wam-visualize`, `hale-wam-visualize-moma` and their renderers: `hale-wam-showcase` is the one visualisation.

### Changed
- README shortened; run instructions moved to `docs/experiments.md` and the folder tree to `docs/architecture.md`.
- README: new animation (`assets/hale_wam_droid.gif`) in place of the old GIFs; decoder choice, DROID one-episode run and current behaviour documented.
- The animation no longer has a comparison step and draws no recorded values; it shows only what the model does.
- The animation shows the predicted text: a WRITE step and a panel with the reply written word by word beside the recorded one. The page is taller.
- Training requires at least 5 predicted frames. Animations print the sampling steps of the frames and the action chunk.
- The architecture animation shows the real forward pass: encoders, the multimodal transformer with its token sequence, then the DiT (given the frame query, the scene and the previous frame), language head and action head. A DECODE step was added.
- The architecture animation is more colourful, captions each step, and draws the MoT experts when MoT is on.
- `train.checkpoint.every_n_steps` now counts optimizer steps (it counted epochs).
- Clearer module names, shown in the parameter summary: `vit_vision_encoder`, `causal_decoder`, `token_embedding`, `positional_encoding`, `flow_matching_action_decoder` and `meanflow_visual_predictor`. Older checkpoints are renamed on load.

### Fixed
- DROID and MoMa read a video's length after closing it and got 0 for ordinary MP4 files; DROID then trained on black frames.
- DROID: task texts and episode lists of LeRobot v2.x were not read; each episode gave one fixed window; actions were differences of past actions instead of the next ones. Every moment is now an item with the next 16 actions and the state at that moment.
- A sample's outputs depended on its batch: empty image slots sat between its images and its text, so training and generation saw different positions. They now sit in front. Checkpoints trained in mixed batches should be retrained.
- EO-Data questions got the wrong images (always the first ones), and the images of other questions and cameras were used as "future frames". Each question now gets its own images. The cached `interleave-temporal` subset has no unused images, so it trains no world model.
- Training GIFs sampled frames without the previous-frame conditioning used in training.
- Rolling out frames could anchor on a blank padding frame in a mixed batch.
- `temporal_weight` is now 0: the loss lowered frame quality (0.5 to 1.8 dB on one sample).
- The flow action head could not learn: predicting the velocity with a plain MLP left a sample error of 0.62 on one overfitted chunk. It now predicts the clean chunk (`flow_prediction: data`, 0.006). Older checkpoints load with `velocity`.
- Predicted actions were lost when a reply ended with `<halo_action><|im_end|>`.
- Generation ran past `<|im_end|>`, so GIFs showed junk text and could plot a stray second action; replies now stop at the end of the turn and special tokens are shown as markers.
- GIF text uses matplotlib's bundled DejaVu Sans (macOS fell back to a tiny bitmap font).
- Training GIFs plotted padded zeros for questions without an action, and the legend overflowed the chart.
- Rolling out predicted frames used a different context vector after the first frame than training does.

### Added
- Training GIFs and the new `hale-wam-showcase` command draw an animated architecture diagram (observation, instruction and state; the model; predicted future and action chunk), as GIF and, from the command, MP4. `viz.min_frames` and `viz.fps_future_frames` were removed.
- `configs/droid_one_episode.yaml`: overfit one DROID episode.
- `configs/smoke_one_sample.yaml`: 25k-step overfit of one sample at 224 px; `viz.diffusion_steps`.

## [Unreleased] - lean DDP trainer, MeanFlow world model

### Fixed
- Samples without `<halo_world_video>` tokens in a batch were conditioned on zero queries instead of the learned per-frame tokens.
- `hale-wam-visualize` and `hale-wam-visualize-moma` loaded images at 224 px whatever size the checkpoint expects.

### Changed
- Training is one readable loop (`training/lean_trainer.py`) with DDP on every CUDA GPU by default (`--nproc`).
- `scripts/` became the package `Navik_VLA.cli` with `hale-wam-*` commands; inference and visualisation logic moved into modules.
- The frame predictor is trained and sampled with MeanFlow (4 steps) instead of flow matching with a 75-step Heun sampler. Retrain world-model weights.

### Removed
- Ray Train, the unused stage dataloaders, `configs/roadmap`, unused metrics, `SelfAttn`, `ActionDecoder`, unimplemented config fields, and the notebooks (branch `backup/notebooks`).

## [Unreleased] - RoPE, removals and data fixes

### Changed
- The built-in decoder uses RoPE by default (`NavikVLMConfig.pos_encoding`). Older checkpoints load with `learned` automatically; resuming one needs `--model_option pos_encoding=learned`.

### Removed
- `VideoVAE` (never used in training), the `local` vision encoder and `MpsRngReplay` (gradient checkpointing is now skipped on Apple GPUs).

### Fixed
- EO-Data1.5M action turns (`<action>`) now carry `<halo_action>` and `<halo_world_video>`; the system prompt no longer spells out a special token; only those pairs train the action head.
- The world model's visual context dropped the newest input frame (zeros with one frame).
- Padded image slots of shorter samples were attended to.
- SSIM / VGG losses and predicted-frame displays treated normalised frames as `[0, 1]` pixels.
- The learning-rate schedule ignored gradient accumulation.
- `scripts/visualize_airoa_moma.py` crashed while predicting frames.

## [Unreleased] - clean-up

### Fixed
- EO-Data1.5M: the prompt no longer asks for frames that are held back as prediction targets, so the default `num_predict_frames: 5` trains.
- AIRoA MoMa: episodes without a state file returned random actions and states marked as valid; they are now empty and masked, with a warning. Validation omits action metrics when no step is valid.
- `scripts/inference.py` normalised input images with 0.5 instead of the training statistics.
- Training GIFs count held-back future frames towards `--vis_min_frames`, so they are still written when only one input frame remains.
- Gradient checkpointing on Apple GPUs: the random state is replayed (`MpsRngReplay`), which fixes the `CheckpointError`.

### Removed
- Deployment code (`Navik_VLA.deploy`, `configs/deploy`, vendor SDK submodules, deploy extras), the project page and its workflows, two scripts that no longer ran (`train_visual_prediction.py`, `visualize_visual_prediction.py`) and loose notes.

### Changed
- `paper/` became `technical_report/`.
- README shortened; comments and docstrings rewritten as short step-by-step notes.

## [Unreleased] - RL and tests moved off main

### Fixed
- `configs/overfit.yaml` crashed on EO-Data1.5M (`num_predict_frames` 5 left too few input frames).
- Training GIFs used `matplotlib.cm.get_cmap`, removed in current matplotlib.
- `scripts/inference.py` unpacked three of the model's four outputs.

### Removed
- `src/Navik_VLA/rl`, `scripts/train_{reinforce,dpo,grpo,dreamer}.py`, `tests/` and the pytest setup. All of it is on the `backup/rl-and-tests` branch.

## [Unreleased] - repository restructure

### Changed
- `config/`, `dataloader/` and `utils/` moved into `src/Navik_VLA/`; imports are `Navik_VLA.*` (no `src/Navik_VLA` on `PYTHONPATH`).
- Building blocks moved to `Navik_VLA.nn`; `models/` keeps the assembled models.
- Tests split into `tests/unit/` and `tests/integration/`.

### Added
- `NavikVLMConfig.moe_router` and the `ROUTERS` registry; `CheckpointLoader` for old and new checkpoints; project `CLAUDE.md`.

### Fixed
- Standalone `HeadAttn` scaled by the model width instead of the head width.
- Training tests patched a loader `train.py` no longer calls.
- HaleBlocks pinned to the branch that provides `hale_core.exceptions`; `decord` limited to Linux.

## Unreleased

- Added Q-Former and gated cross-attention image projectors, selected with `NavikVLMConfig.proj_type` (`mlp` | `qformer` | `gated_cross_attention`), plus `--projector_type` / `--num_query_tokens` in `scripts/train.py`
