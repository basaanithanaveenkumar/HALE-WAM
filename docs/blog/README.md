# HALE-WAM blog

Posts are grouped by topic, not by the date they were written. The reading copy of
each post lives on the [project page](../../project-page/blog/index.html), and the
Markdown source lives here under `docs/blog/`.

## World-action models

- [Teaching a robot policy to imagine](2026-09-28-teaching-a-policy-to-imagine.md) —
  one backbone, four kinds of token, three heads, and the tricks that kept the imagined
  frames from collapsing into blur.

## Generative samplers: MeanFlow & VITA-WAM

- [MeanFlow: imagining a future frame in 4 jumps](meanflow.md) —
  learning the average chord velocity `u(z_t, r, t)` for 1- to 4-step DiT imagination.
- [VITA-WAM and its inspiration in HALE-WAM](vita-wam.md) —
  flowing directly from vision-language latents to action chunks without a noise start.

## Geometry & alignment

- [Aligning depth, language, and robot action](alignment-depth-language-action.md) —
  multi-camera forward-kinematics depth-warp consistency and shared causal grounding.
- [Teaching a robot's imagination to see in 3-D, with sharp edges](../../project-page/blog/sharp-geometry/index.html) —
  depth and surface normals from DA3 + Depth-Pro-style zoomed tile fusion.

## Vision backbones & 3-D lifting

- [Small SOTA vision encoders & 3-D spatial lifting](vision-backbones-and-lifting.md) —
  FastViT-T8/SA12, SigLIP, DINOv2, InternViT-300M, trainable projectors, all 8 Halos-lift
  lifters, and TensorBoard feature collapse metrics.

## Language backbones & Omni

- [LFM3-1.7B with LoRA & universal special tokens](lfm3-backbones-lora.md) —
  `LiquidAI/LFM3-1.7B(-Base)` defaults with LoRA and dynamic universal `<act_k>` tokens.
- [LFM3-Omni-2B: no-lift default & pre-projector lifting](lfm3-omni.md) —
  end-to-end Omni backbone with lifting off by default and optional pre-projector lifting.

## Streaming data

- [Per-robot streaming datasets on Hugging Face](streaming-robot-datasets.md) —
  separate public Parquet streaming repos for ALOHA, Unitree G1, and DROID (`pretrain`,
  `midtrain`, `finetune`).

## RL with learned rewards

- [From egocentric video to clipped PPO: the HALE-WAM recipe](./three-stage-rl-recipe.md) —
  4-stage training recipe (`FastViT-T8` + `TPVFormer` + `LFM3-1.7B`), live bug fixes, PPO collapse ablations, and 4-quadrant BC vs RL MuJoCo rollouts.
- [PPO with a plug-and-play VLM reward](../ppo_vlm_reward.md) —
  `VLM_MODELS` (`LiquidAI/LFM3-VL-2B`, Qwen-VL, SmolVLM2) + `REWARD_JUDGES` for PPO.
