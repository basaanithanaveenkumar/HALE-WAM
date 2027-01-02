# Flow matching against MeanFlow, by ODE steps

`hale-wam-step-compare` takes a checkpoint, predicts the next frame of a few dataset samples, and
samples it twice from the **same noise**:

- **flow matching**: Euler steps on the instantaneous velocity `u(z, t, t)`;
- **MeanFlow**: steps on the average velocity `u(z, r, t)` over each step.

Both use the one network in the checkpoint. There is no separate flow-matching model: MeanFlow
training draws `r = t` for 75 % of the samples, which is plain flow matching.

```bash
hale-wam-step-compare \
  --checkpoint outputs/experiments/droid_with_mot/navik_vla_epoch250.pt \
  --droid_data_root outputs/data/droid_one_episode
# -> outputs/showcase/step_compare.gif, .mp4 and step_compare_<n>.png (one per moment)
```

Options: `--steps 1,2,4,8,16,32` (step counts), `--reference_steps 64`, `--moments 3`, `--webp`.
A run takes about a minute on a laptop.

## What the picture shows

One row per method, one column per step count, and under each picture its PSNR against the
**converged reference**: flow matching with `--reference_steps` steps. The curve below repeats
those numbers. The reference is flow matching itself, so it favours flow matching at high step
counts; that is printed on every frame.

```mermaid
flowchart LR
    noise[one noise] --> fm[flow matching: N Euler steps]
    noise --> mf[MeanFlow: N steps]
    noise --> ref[flow matching: 64 steps = reference]
    fm --> psnr[PSNR vs reference]
    mf --> psnr
    ref --> psnr
```

## What it showed on the checkpoints in `outputs/experiments`

Three moments of one episode, PSNR against the 64-step reference:

- On `droid_with_mot` and `droid_without_mot` (epoch 250) MeanFlow is 1 to 3 dB closer than flow
  matching at 1 to 4 steps in two of three moments, and about level in the third.
- On `aloha_bimanual_bc` (epoch 2) MeanFlow is 1 to 3 dB closer at 1 to 4 steps and level at 16.
- On `g1_humanoid_bc` (epoch 2, barely trained) MeanFlow is ahead in only one of three moments at
  1 step, and ends 6 to 16 dB behind at 32 steps.
- At 32 steps flow matching is ahead on most checkpoints, by up to 3 dB. That is partly the
  reference: it is flow matching's own answer.

So on these checkpoints MeanFlow's speed-up is real but small, and it does not hold on every
checkpoint. The predicted frame also changes little between 1 and 32 steps for either method,
because it is almost determined by the previous frame. Against the *recorded* frame the model is
worse than copying the last frame in most moments, so a clearer gap would need a better trained
predictor.
