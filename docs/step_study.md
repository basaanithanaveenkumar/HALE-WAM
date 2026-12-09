# Step study: train flow matching and MeanFlow, then compare by ODE steps

`hale-wam-step-compare` ([step_compare.md](step_compare.md)) samples one network two ways. This study asks
the sharper question: if one model is **trained** with plain flow matching and another with MeanFlow,
how many ODE steps does each need?

## 1. Train the pair

Two runs on the one-episode DROID data, identical except for `meanflow_ratio` (the share of training
samples that train an interval `r < t`; at 0 every sample trains the instantaneous velocity, which is
plain flow matching). `--seed` makes both start from the same weights and data order.

```bash
hale-wam-train --config configs/droid_one_episode_meanflow.yaml      --seed 0   # meanflow_ratio 0.25
hale-wam-train --config configs/droid_one_episode_flow_matching.yaml --seed 0   # meanflow_ratio 0.0
```

Each takes several hours on an Apple GPU (8,000 steps) and writes to its own folder under
`outputs/experiments/step_study_*`.

One difference to keep in mind: the perceptual and SSIM terms of the frame loss use only the samples
with `r = t`, so the flow-matching run applies them to every sample and the MeanFlow run to a quarter.

## 2. Compare

```bash
hale-wam-step-study \
  --flow_matching_ckpt outputs/experiments/step_study_flow_matching/halo_vla_epoch250.pt \
  --mean_flow_ckpt     outputs/experiments/step_study_meanflow/halo_vla_epoch250.pt \
  --droid_data_root outputs/data/droid_one_episode
# -> outputs/showcase/step_study.png and step_study.json
```

Three lines are sampled at 1, 2, 4, 8, 16 and 32 steps, from the same noise:

| Line | Model | Sampler |
|---|---|---|
| flow matching | trained with `r = t` | Euler steps |
| MeanFlow | trained with intervals | MeanFlow steps |
| MeanFlow model, Euler steps | trained with intervals | Euler steps, to separate training from sampler |

Every future frame is conditioned on the recorded frame before it, as in training, so a score measures
the sampler and not roll-out drift. Two scores are reported, both as PSNR in dB:

- **against the recorded frame**: what both models were trained to produce. This can reward blur.
- **against the model's own converged sample** (`--reference_steps`, 128): pure integration error.

Error bars are the standard error over moments (default 6), each averaged over its 5 frames and
4 noise seeds, because frames and seeds of one moment resemble each other.
