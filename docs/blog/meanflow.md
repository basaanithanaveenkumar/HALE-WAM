# MeanFlow: imagining a future frame in 4 jumps

## Why

Standard diffusion or flow matching requires 25-50 Euler steps per predicted frame. Over a 5-frame world-model horizon, that becomes 125-250 DiT evaluations per control step.

## What

HALE-WAM trains its `VisualDiTPredictor` with **MeanFlow** (`src/Navik_VLA/models/visual_prediction/mean_flow.py`), learning the average chord velocity `u(z_t, r, t)` via a single forward-mode `torch.func.jvp` pass on 25% of batch samples (`meanflow_ratio: 0.25`) alongside 75% standard flow matching (`r = t`). Default world-model inference uses **4 sampling steps** (`dit.num_sample_steps: 4`).

## Key settings

- `meanflow_time_mean: 0.0`, `meanflow_time_std: 1.6`: keeps the noisy end `t -> 1` well trained so 1-to-4-step generation from pure noise works.
- `meanflow_adaptive_power: 0.5`: down-weights outlier JVP residuals.
- Step comparisons and visualizations: `hale-wam-step-compare`, `hale-wam-step-study`, and `hale-wam-meanflow-film`.
