# Step study: train flow matching and MeanFlow, then compare by ODE steps

`hale-wam-step-compare` ([step_compare.md](step_compare.md)) samples one network two ways. This study asks
the sharper question: if one model is **trained** with plain flow matching and another with MeanFlow,
how many ODE steps does each need?

## 1. Train the pair

Two runs on the one-episode DROID data, identical except for `meanflow_ratio` (the share of training
samples that train an interval `r < t`; at 0 every sample trains the instantaneous velocity, which is
plain flow matching). `--seed` makes both start from the same weights and data order.

```bash
hale-wam-train --config configs/droid/droid_one_episode_meanflow.yaml      --seed 0   # meanflow_ratio 0.25
hale-wam-train --config configs/droid/droid_one_episode_flow_matching.yaml --seed 0   # meanflow_ratio 0.0
```

Each takes several hours on an Apple GPU (8,000 steps) and writes to its own folder under
`outputs/experiments/step_study_*`.

One difference to keep in mind: the perceptual and SSIM terms of the frame loss use only the samples
with `r = t`, so the flow-matching run applies them to every sample and the MeanFlow run to a quarter.

## 2. Compare

```bash
hale-wam-step-study \
  --flow_matching_ckpt outputs/experiments/step_study_flow_matching/navik_vla_epoch250.pt \
  --mean_flow_ckpt     outputs/experiments/step_study_meanflow/navik_vla_epoch250.pt \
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

## 3. Result (one episode, one seed, 6 moments)

Two 250-epoch runs on DROID episode 0 (`--seed 0`, 8,000 steps each), scored with the command above.
PSNR in dB; standard error over moments is 0.2 to 0.6 dB.

| Against the recorded frame | 1 step | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| flow matching, Euler | **24.13** | 23.93 | 23.54 | 23.19 | 22.96 | 22.82 |
| MeanFlow, MeanFlow steps | 23.28 | 23.37 | 23.29 | 23.20 | 23.14 | 23.09 |
| MeanFlow model, Euler | **24.45** | 24.27 | 23.87 | 23.54 | 23.32 | 23.19 |

| Against the model's own 128-step sample | 1 step | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| flow matching, Euler | 29.52 | 32.19 | 35.84 | 40.41 | 45.51 | 51.11 |
| MeanFlow, MeanFlow steps | **31.89** | **35.09** | **38.23** | **42.20** | **47.20** | **52.54** |
| MeanFlow model, Euler | 30.21 | 33.03 | 36.72 | 41.18 | 46.33 | 51.90 |

What this supports and what it does not:

- **Supported:** a MeanFlow step lands closer to the model's own converged sample than a flow-matching
  step. At 1 step it is 2.4 dB closer, at 2 steps 2.9 dB, and the gap shrinks to 1.4 dB by 32 steps.
  Part of that comes from the sampler and part from the training (the Euler row of the same model is in between).
- **Not supported:** that fewer MeanFlow steps give *better pictures*. Against the recorded frame, flow matching
  is as good at 1 step as MeanFlow at any step count, and its score falls as steps increase (more steps
  sharpen the sample away from the blurry average that PSNR favours). The "fewest steps within 0.5 dB
  of its own best" summary is 32 for every line, so it separates nothing here.
- **Limits:** one episode the models were trained on, one seed, 6 moments; the converged reference is each
  model's own, so the second table compares integration error, not quality.

Plot: `outputs/showcase/step_study.png`.
