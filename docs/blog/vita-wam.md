# VITA-WAM and its inspiration in HALE-WAM

## Why

Standard diffusion and flow-matching action heads start from random Gaussian noise `z_0 ~ N(0, I)` and spend 10-50 Euler steps sculpting a robot trajectory. That adds latency and forces a separate action network to re-read visual features through cross-attention.

## What

HALE-WAM integrates **VITA** (Vision-Instruction-to-Action via Latent Flow Matching) under `src/Navik_VLA/models/vita/`, `configs/vita/`, and `hale-wam-vita-toy`. Instead of starting from noise, VITA initializes the flow ODE directly at the vision-language latent `z_0` and transports it along a straight path to the action latent `z_1`, stabilized by Flow Latent Alignment (FLA).

## How it connects to HALE-WAM

1. **Latent anchor:** In `NavikVLM`, the `<halo_action>` token hidden state plays the same role as VITA's latent `z_0` — summarizing frames, proprioceptive state, and instruction in one vector.
2. **Toy and DROID benchmarks:** `configs/vita/toy.yaml`, `configs/vita/toy_k2.yaml`, and `configs/vita/toy_no_fla.yaml` isolate the effect of `k`-step integration and FLA on CPU, while `hale-wam-droid-compare` compares VITA against Mixture-of-Transformers and 24-step flow matching.
3. **Limits:** Pure deterministic `z_0 -> z_1` flow can average multimodal trajectories unless paired with noise injection or a stochastic flow head.
