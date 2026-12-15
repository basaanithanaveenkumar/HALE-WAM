# DROID comparison: speed, latency, throughput and accuracy

Measured on 5 December 2026 on an Apple M4 (10 cores, 24 GB), on the GPU (`mps`) and the CPU.

**Read this first.** Both runs overfit **one DROID episode** (131 moments, 16-step action chunks, 5 future frames). Every accuracy number below is fit on training data, not generalisation. Each model was trained once. Other programs were running on the machine, so treat timing differences under about 15% as noise.

```bash
hale-wam-droid-compare --config configs/droid/droid_compare.yaml   # accuracy, speed, vita, vita_speed, controls
```

## 1. Without and with Mixture of Transformers (MoT)

Both trained for 8,000 steps. The run without MoT was resumed once from its epoch-63 checkpoint; the MoT run was not.

### Speed

Medians of 30 calls (20 for training), the two models timed alternately. "Policy" is the backbone pass plus 24-step action sampling, without frame prediction.

| | GPU, no MoT | GPU, MoT | CPU, no MoT | CPU, MoT |
|---|---|---|---|---|
| Backbone latency, batch 1 (ms) | 19.0 | 48.1 | 21.0 | 22.7 |
| Policy latency, batch 1 (ms) | 26.6 | 63.4 | 21.2 | 23.5 |
| Throughput, batch 1 (samples/s) | 37.6 | 15.8 | 47.3 | 42.5 |
| Throughput, batch 4 (samples/s) | 70.1 | 46.9 | 54.4 | 51.3 |
| Throughput, batch 16 (samples/s) | 92.3 | 75.4 | 57.4 | 53.1 |
| Training step, batch 4 (s) | 3.23 | 3.31 | 8.5 | 8.3 |

* Parameters: 21.73 M without MoT, 22.26 M with it.
* MoT is **2.4 times slower per sample on the GPU** and about 10% slower on the CPU. A likely cause, read from the code and not profiled: `nn/mot/per_expert.py` picks each expert's tokens with boolean masks, which is costly on this GPU.
* Training speed shows no clear difference. CPU training steps varied from 4.8 s to 13 s. The training logs give a median epoch of 66.5 s without and 70.9 s with MoT, but those runs happened at different times with video rendering alongside.

### Accuracy

Action errors are in the dataset's units, averaged over 3 noise seeds. Always answering the mean action gives MSE 0.0513 (MAE 0.160).

| | No MoT | MoT |
|---|---|---|
| Action MSE, 24 steps | **0.0033** | 0.0054 |
| Action MAE, 24 steps | **0.030** | 0.039 |
| Action MSE, 1 step | **0.0061** | 0.0082 |
| Next-token accuracy of the text | 100% | 100% |
| Future-frame PSNR, 4 MeanFlow steps (dB) | 22.29 | 22.52 |
| Future-frame PSNR, 1 MeanFlow step (dB) | 22.28 | 22.35 |

* On this episode MoT **loses action accuracy** (MSE up 66%) and gains 0.2 dB on frames. Its final training action loss was lower (0.040 against 0.045), so the training loss alone would have suggested the opposite.
* **The frame predictor is barely better than copying the last observed frame**, which scores 21.65 dB.

## 2. Fewer sampler steps (model without MoT)

| Action steps | 24 | 10 | 4 | 1 |
|---|---|---|---|---|
| Action head latency, GPU (ms) | 5.9 | 2.4 | 1.2 | 0.5 |
| Action head latency, CPU (ms) | 2.6 | 0.9 | 0.4 | 0.1 |
| Action MSE | 0.0033 | 0.0034 | 0.0038 | 0.0061 |

| MeanFlow steps per frame | 4 | 1 |
|---|---|---|
| 5 future frames, GPU (ms) | 341 | 88 |
| 5 future frames, CPU (ms) | 422 | 111 |
| PSNR (dB) | 22.29 | 22.28 |

* Going from 24 to 10 action steps costs almost nothing (MSE up 5%). At 4 steps it is up 16%, at 1 step it nearly doubles. The saving is a few milliseconds next to a 19 ms backbone.
* **One MeanFlow step makes frame prediction about 3.8 times faster with the same PSNR.** (PSNR favours blurry pictures; look at the videos before relying on this.)

## 3. A VITA action head on the same model

The decoder of the model without MoT is frozen. A VITA head is trained on its states for 3,000 steps (batch 32, FLA with 1 step). The Q-Former reads the 588 image-token states as visual memory and the 79 text-token states as words. See the [walkthrough](vita_wam_walkthrough.md) for the method.

Three controls separate the method from unequal inputs and training budgets.

### Accuracy (2 seeds)

| Action head | Input | Steps | MSE | MAE |
|---|---|---|---|---|
| Current flow head, as trained with the model | action state | 24 | 0.0033 | 0.030 |
| Current flow head, retrained on frozen states | action state | 24 | 0.0011 to 0.0013 | 0.018 |
| Current flow head, retrained on frozen states | action state | 1 | 0.0025 to 0.0028 | 0.028 to 0.030 |
| Plain MLP regression, no flow | action state | none | 0.00017 to 0.00018 | 0.0055 to 0.0057 |
| VITA head | action state only | 1 | 0.00016 to 0.00017 | 0.0060 to 0.0061 |
| VITA head | all decoder states | 1 | **0.00009 to 0.00012** | 0.0047 to 0.0053 |
| VITA head | all decoder states | 10 | 0.00011 to 0.00027 | 0.0055 to 0.0074 |

* VITA's error is far below the current head's, **but a plain MLP regression gets almost all of that**. On one memorised episode, the gain comes from predicting deterministically instead of sampling from noise. It is not evidence for VITA flow matching itself.
* Reading all decoder states adds a smaller gain on top.

### Speed

Measured in one session, the heads timed alternately. "Total" includes the backbone.

| Batch 1 | GPU head (ms) | GPU total (ms) | CPU head (ms) | CPU total (ms) |
|---|---|---|---|---|
| Flow head, 24 steps | 8.8 | 35.7 | 2.5 | 23.9 |
| Flow head, 1 step | 0.7 | 24.9 | 0.1 | 20.7 |
| VITA head, 1 step | 7.5 | 30.5 | 3.9 | 23.4 |

| Throughput, batch 16 (samples/s) | GPU | CPU |
|---|---|---|
| Flow head, 24 steps | 72 | 58 |
| VITA head, 1 step | 59 | 55 |

* **The VITA head is not faster here.** Its Q-Former attends over 667 tokens, which costs more than 24 passes of the small flow MLP on the CPU and only slightly less on the GPU. VITA-WAM is fast because it replaces 10 passes of a 1-billion-weight transformer; this model's head is 2.6 M weights.
* Size: flow head 2.59 M weights; VITA head 3.06 M (2.99 M used at run time).

## What to take from this

1. Keep MoT off for this setup: slower on the GPU and less accurate on actions.
2. Use 10 action steps, and try 1 MeanFlow step per frame; that is where the time is.
3. Do not adopt the VITA head on this evidence. To test it fairly: several episodes with held-out ones, a plain regression head as a baseline, and training jointly with the backbone.

## Not covered

No CUDA GPU, no held-out data, no closed-loop robot or simulator success rate, and the released VITA-WAM checkpoints were not run. The VITA head was trained on a frozen decoder, without the video loss.

Raw results are written to the config's `output_dir` as `accuracy.json`, `speed.json`, `vita.json`, `vita_speed.json` and `controls.json`. The 4-versus-1 frame timing and the copy-last-frame PSNR came from short one-off scripts that are not in the repository.
