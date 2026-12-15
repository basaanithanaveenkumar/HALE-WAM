# HALE-WAM blog

Engineering posts organized along the 4 recipe tracks (rendered on the [blog hub](../../project-page/blog/index.html); Markdown sources live under `docs/blog/` and `docs/`).

## Track 01 · Stage 1 Trunk, Backbones & Universal Tokens

- [Teaching a robot policy to imagine](2026-09-28-teaching-a-policy-to-imagine.md) —
  one causal decoder, four token types, three output heads, and the anti-blur training tricks.
- [LFM3-1.7B with LoRA & universal special tokens](lfm3-backbones-lora.md) —
  `LiquidAI/LFM3-1.7B(-Base)` defaults with LoRA and unified `<act_k>` token layouts.
- [LFM3-Omni-2B: no-lift default & pre-projector lifting](lfm3-omni.md) —
  running `LFM3-Omni-2B` natively without lifting or toggling optional pre-projector 3-D BEV.
- [Visualizing every HALE-WAM architecture](../../project-page/blog/architecture-variants/index.html) —
  animated 5-phase diagrams for Without Omni (2-D vs TPVFormer), LFM3-Omni (Native vs Pre-Projector Lift), Depth-Action Consistency, MoT, and Dual-System VLA.

## Track 02 · Stages 1–2 Vision Encoders, 3-D Lifting & Fast Samplers

- [Small SOTA vision encoders & 2-D to 3-D lifting](../../project-page/blog/vision-backbones-and-lifting/index.html) —
  FastViT-T8/SA12, SigLIP, DINOv2, InternViT-300M, trainable projectors, and all 8 Halos-lift lifters ([docs guide](../lifting.md)).
- [Vision encoder variants & sub-variants in HALE-WAM](../../project-page/blog/vision-encoder-variants/index.html) —
  paper-style taxonomy and layer internals across `timm` (`fastvit_t8`/`sa12`, `convnext_tiny`, `eva02_tiny`), HF ViTs (`clip`, `dinov2`, `siglip`, `siglip2`, `internvit_300m`), and `halo_vit` ([reference doc](../vision_and_lifting.md)).
- [All 8 spatial lifting techniques in Halos-lift & HALE-WAM](../../project-page/blog/lifting-techniques/index.html) —
  high-level architecture and core equations across `mlp_view`, `simple_bev`, `depth_warp`, `lift_splat`, `tiim`, `bevformer`, `tpvformer`, and `alpamayo` ([reference doc](../vision_and_lifting.md)).
- [TPVFormer tri-planes: CVHA, ICA, and 2-D sharing](../../project-page/blog/tpvformer-triplanes/index.html) —
  orthogonal `xy`/`xz`/`yz` planes, `CVHA -> ICA -> FFN` layer walkthrough, 3 plane projectors, and `share_image_features` ([lifting docs](../lifting.md)).
- [MeanFlow: imagining a future frame in 4 jumps](meanflow.md) —
  learning the average chord velocity `u(z_t, r, t)` for 1- to 4-step DiT imagination.
- [VITA-WAM and its inspiration in HALE-WAM](../../project-page/blog/vita-wam/index.html) —
  flowing directly from Q-Former latents to action chunks ([walkthrough](../vita_wam_walkthrough.md)).
- [ACT Flow Matching & action-labeled egocentric pretraining](../../project-page/blog/act-flow-and-egocentric-actions/index.html) —
  53.69M Action Chunking Transformer (`ACTFlowBlock`), 235.12M MeanFlow DiT, clean startup logging, and 20-D `arete-robotics/egocentric-10k-actions-sample` streaming.

## Track 03 · Stage 2 Sharp Geometry & Depth-Action Consistency

- [Sharp depth from DA3 and ML Depth Pro](../../project-page/blog/sharp-geometry/index.html) —
  depth and surface normals from DA3 + Depth-Pro-style zoomed tile fusion ([geometry targets](../geometry_targets.md)).
- [Making a robot's eyes and hands agree](../../project-page/blog/depth-action-consistency/index.html) —
  wrist camera depth warping consistency residual ([consistency docs](../depth_action_consistency.md)).
- [Aligning depth, language, and robot action](alignment-depth-language-action.md) —
  multi-camera forward-kinematics residuals and shared causal grounding.

## Track 04 · Stages 3–4 Streaming Data, Recipe & Closed-Loop RL

- [Per-robot & LIBERO streaming datasets on Hugging Face](../../project-page/blog/streaming-robot-datasets/index.html) —
  isolated Parquet streams for ALOHA, Unitree G1, DROID, and all LIBERO suites ([Hub dataset guide](../hf_dataset.md)).
- [From egocentric video to clipped PPO: the HALE-WAM recipe](./three-stage-rl-recipe.md) —
  end-to-end 4-stage recipe, live bug fixes, PPO collapse ablations, and 4-quadrant BC vs RL MuJoCo rollouts.
- [PPO with a plug-and-play VLM reward generator](../ppo_vlm_reward.md) —
  `VLM_MODELS` (`LiquidAI/LFM3-VL-2B`, Qwen-VL, SmolVLM2) + `REWARD_JUDGES` for PPO.
- [Stochastic Flow-Matching SDEs for Multi-Trajectory RL & Depth Consistency](../../project-page/blog/sde-flow-rl/index.html) —
  ODE→SDE Gaussian log-probabilities across `N` trajectories, `N` depth maps (RGB/normals omissible), `EgoMotionHead`, `OpticalFlowLoss`, Mac MPS `bf16` vs `fp16` benchmarks, and flow-RL references.
