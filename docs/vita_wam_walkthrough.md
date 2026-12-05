# VITA-WAM explained: a beginner's walkthrough and replication guide

Dec 5, 2026 · @Naveen

Paper: Zhao, Gao et al., *VITA-WAM*, arXiv:2611.31195v1. Code: [ucd-dare/VITA-WAM](https://github.com/ucd-dare/VITA-WAM) (Apache-2.0), read at commit `63b1396` (4 December 2026).

## The big idea

VITA-WAM makes robot actions faster by starting the generation from a summary of what the robot sees, instead of from random noise. The paper calls this VITA flow matching.

* **The usual way (Fast-WAM and similar).** Start with random static. Clean it up into actions over 10 small steps. At every step, look back at the images and instruction to work out where to go.
* **The VITA way.** First boil the images, instruction and robot state down to one list of 512 numbers, called `z0`. Then move from `z0` to the action code `z1` in a single step. Nothing needs to be looked up again, because `z0` already carries it.

Think of a taxi. The usual way starts at a random street corner and asks for directions at every turn. VITA starts the taxi next to the destination, so one short drive is enough.

```mermaid
flowchart LR
    obs["images, instruction,<br/>robot state"] --> video["video transformer<br/>(one pass, current frame)"]
    video -- keys and values --> q["Q-Former"]
    obs --> q
    q -- z0 --> dit["action transformer<br/>(no image or text input)"]
    dit -- "K = 1 or 2 steps" --> z1["z1"]
    z1 --> dec["action decoder"] --> act["32 actions"]
    demo["demonstrated actions<br/>(training only)"] --> enc["action encoder"] -- "target z1" --> dit
    classDef new fill:#ffe08a,stroke:#b07d00,color:#222;
    class q,dit new;
```

The two highlighted boxes are where it differs most from Fast-WAM. The action encoder and decoder are new as well.

**What a "world action model" is.** It is a robot policy that also learns, during training, to predict how the camera view will change. That video-prediction practice helps the network understand cause and effect. At run time VITA-WAM does not generate any video.

## What is in the code repository

The repository can run and score the released models, but it cannot train them: the README lists training code as not yet released.

| File (under `src/vita_wam/` unless noted) | What it does, in plain words |
|---|---|
| `models/wan22/policy.py` | The conductor. Connects all parts; `infer_action()` is the run-time entry point |
| `models/wan22/wan_video_dit.py` | The video transformer, taken from Wan 2.2 |
| `models/wan22/mot.py` | Runs the video and action transformers; grabs the video features the Q-Former needs |
| `models/wan22/action_source_token_query_video_kv.py` | The Q-Former actually used by the released models |
| `models/wan22/action_source_token_query_multi.py`, `action_source_token_query.py` | Parent classes of that Q-Former (layers and readout) |
| `models/wan22/action_autoencoder.py` | Action encoder (training only) and the wrapper around the decoder |
| `models/wan22/action_decoder_temporal.py` | Turns 512 numbers back into 32 actions |
| `models/wan22/action_dit.py` | The action transformer that makes the step from `z0` to `z1` |
| `models/wan22/schedulers/scheduler_continuous.py` | The step sizes for flow matching |
| `models/wan22/wan_video_vae.py`, `wan_video_text_encoder.py` | Image compressor and text encoder |
| `datasets/lerobot/` | Normalising robot state and actions |
| `eval/episode.py`, `scripts/evaluate.py` (repo root) | Run the policy in the LIBERO simulator and count successes |
| `configs/k1.yaml`, `configs/k2.yaml` (repo root) | All sizes and settings; the two files differ only in the number of steps (1 or 2) |

Start reading at `infer_action()` in `policy.py` and follow the calls. Several other files, such as `action_source_workspace.py`, look like leftovers from experiments and are not needed to understand the method.

## Step-by-step walkthrough

The model has six parts. The snippets below are shortened to show the idea. Runnable code that follows the released modules is in this repository:

| Part | Here |
|---|---|
| Q-Former (`z0`) | [`nn/vita/source_qformer.py`](../src/Halo_VLA/nn/vita/source_qformer.py), [`source_block.py`](../src/Halo_VLA/nn/vita/source_block.py) |
| Action autoencoder (`z1`) | [`nn/vita/action_encoder.py`](../src/Halo_VLA/nn/vita/action_encoder.py), [`action_decoder.py`](../src/Halo_VLA/nn/vita/action_decoder.py) |
| Action transformer | [`nn/vita/velocity_network.py`](../src/Halo_VLA/nn/vita/velocity_network.py), [`velocity_block.py`](../src/Halo_VLA/nn/vita/velocity_block.py) |
| Path, loss weighting, sampler | [`nn/vita/latent_flow.py`](../src/Halo_VLA/nn/vita/latent_flow.py) |
| Losses and the policy | [`models/vita/`](../src/Halo_VLA/models/vita) |
| Toy task, training, scoring | [`dataloader/toy_dots/`](../src/Halo_VLA/dataloader/toy_dots), [`training/vita_toy_trainer.py`](../src/Halo_VLA/training/vita_toy_trainer.py), [`vita_toy_evaluator.py`](../src/Halo_VLA/training/vita_toy_evaluator.py) |

A shape such as `[B, 98, 3072]` means: a batch of B examples, each with 98 items, each item a list of 3072 numbers.

### Step 1: Prepare the inputs

**Plain words.** Put both camera views side by side, squeeze pixel values into the range -1 to 1, and scale the robot state the same way.

**Real model.** Image `[B, 3, 224, 448]`, state `[B, 8]` (hand position, hand rotation, two finger positions). The instruction is wrapped in a fixed sentence: "A video recorded from a robot's point of view executing the following instruction: ...".

```python
image = torch.cat([main_cam, wrist_cam], dim=-1)     # [B, 3, 224, 448]
image = image * (2.0 / 255.0) - 1.0                  # 0..255 -> -1..1
state = 2 * (state - lo) / (hi - lo) - 1             # lo, hi come from training data
```

### Step 2: Look at the scene once

**Plain words.** A frozen image compressor (VAE) shrinks the picture. A large pretrained video transformer (Wan 2.2) then studies it. VITA-WAM keeps the notes from its last layer. These notes are called keys and values: a key says "what is here", a value says "the details".

**Real model.** Compressed image `[B, 48, 1, 14, 28]`, then 98 patch tokens of width 3072. Keys and values are each `[B, 98, 3072]`. The video transformer also reads the instruction and state during this pass. The state part matters more than it looks (see Step 3).

```python
class ToyVisionEncoder(nn.Module):            # stands in for VAE + video transformer
    def forward(self, image, state):
        tokens = self.cnn(torch.cat([image, coordinates], 1)).flatten(2).transpose(1, 2)
        tokens = tokens + self.state_projection(state).unsqueeze(1)   # the video pass sees the state
        return self.to_key(tokens), self.to_value(tokens)             # [B, patches, 128]
```

### Step 3: Boil everything down to z0 (the Q-Former)

**Plain words.** Imagine 16 interviewers. Each one first compares notes with the others, then reads the instruction and robot state, then looks at the image notes. This repeats for 4 rounds. A final editor combines their 16 answers into one summary, `z0`.

**Real model.** 16 learned queries of width 512, 4 blocks, 8 attention heads. Output `z0` is `[B, 1, 512]`. About 27.6 million weights. Queries and keys are RMS-normalised in every attention.

```python
# one block: questions talk, then read text + state, then read the image
q = q + self_attn(n1(q), n1(q))
q = q + text_attn(n2(q), semantic, mask)             # semantic = words + robot state
q = q + vis_attn(n3(q), k, v)                        # k, v come from Step 2
q = q + ffn(n4(q))

# after all blocks: one extra query merges the 16 into 1
r = readout + readout_attn(n5(readout), n6(q))
z0 = out(n7(r[:, 0]))                                # [B, 512]
```

In the repository this is `VideoKVQueryLatentActionSource` and its parent classes.

**A catch about the robot state.** Before it enters the Q-Former, the state goes through `LayerNorm`. That removes its average and its scale: two of the 8 numbers' worth of information in the real model, and nearly everything when the state has only 2 numbers (only "which is larger" survives). The released model still has the exact values, because the video transformer receives the raw state too (`_append_proprio_to_context` in `policy.py`). If you copy the Q-Former into your own model, keep that second route. The first version of the packaged toy here left it out: two different start positions gave the same actions, and the FLA loss stalled near 0.15 while the other two losses looked healthy.

### Step 4: Give actions their own code, z1 (the action autoencoder)

**Plain words.** Flow matching needs the start and the end to be the same size. So an encoder turns a chunk of actions into 512 numbers, and a decoder turns them back. It works like zipping and unzipping a file, except that here the code (512) is larger than the raw chunk (32 x 7 = 224).

**Real model.** The encoder is four 1D convolutions that halve the time axis (32, 16, 8, 4, 2). The decoder doubles it back (2, 4, 8, 16, 32), with a residual block after every doubling. The encoder is used only in training.

```python
# encoder: actions [B, 32, A] -> z1 [B, 512]
for _ in range(4):
    layers += [nn.Conv1d(c, 512, kernel_size=5, stride=2, padding=2), nn.ReLU()]
    c = 512
z1 = linear(conv(actions.transpose(1, 2)).flatten(1))

# decoder: z [B, 512] -> actions [B, 32, A]
x = residual(seed(z).view(B, channels, 2))           # start with 2 time steps
for block in up_blocks:                              # 4 doublings
    x = F.interpolate(x, scale_factor=2, mode="linear", align_corners=False)
    x = block(x)                                     # conv, then a residual block
actions = out(F.silu(norm(x))).transpose(1, 2)
```

### Step 5: Move from z0 to z1 (the action transformer)

**Plain words.** The network answers one question: "I am at this point; which way do I move?" The answer is called the velocity. You take a step in that direction. With K = 1 you take one big step; with K = 2, two half steps.

**Watch the direction.** The paper counts time from 0 (start) to 1 (end). The code counts a noise level called sigma from 1 (start) down to 0 (end). So in the code the velocity points from `z1` to `z0`, and the step size is negative.

```python
def rollout(velocity, z0, k_steps):
    z = z0
    sigmas = torch.linspace(1.0, 0.0, k_steps + 1)
    for i in range(k_steps):
        delta = sigmas[i + 1] - sigmas[i]            # negative
        z = z + delta * velocity(z, 1000 * sigmas[i].expand(len(z)))
    return z                                         # K = 1 gives z0 - velocity(z0, 1000)
```

**Real model.** 30 transformer layers, width 1024, about 1.02 billion weights. It gets only `z` and the step number: no images, no text.

Three things you can see in the code that the headline numbers do not show:

* **It processes a single token.** Self-attention over one token has nothing else to attend to, so it acts as a plain linear layer. The "transformer" behaves like a deep feed-forward network (MLP).
* **The layers that would read text are still stored but skipped.** They are about 378 million of its weights (37%).
* **The query and key weights of self-attention have no effect either.** With one token the attention weight is always 1, whatever the queries and keys are. That is another 189 million weights. Together, about 567 million of the 1,022 million weights (55%) do not change the output. Both counts come from building the released class; replacing its query and key weights with random numbers leaves its output unchanged.

### Step 6: Decode and act

**Plain words.** Turn the final code into 32 actions, undo the scaling, run the first 10 on the robot, then look again.

```python
@torch.no_grad()
def predict(image, instruction, state, k_steps=1):
    k, v = vision(image, state)                      # Step 2
    z0 = qformer(k, v, instruction, state)           # Step 3
    z1_hat = rollout(velocity, z0, k_steps)          # Step 5
    return decoder(z1_hat)                           # Step 4, decoder half
```

The released LIBERO evaluator also flips the gripper sign and rounds the gripper command to open or closed.

## Training and inference loops

Training teaches four lessons at once. Since the repository has no training code, this section is rebuilt from the paper's appendix and the toy version, not copied from the authors.

| Loss | Question it asks | Weight |
|---|---|---|
| Video flow matching | Can you predict how the camera view changes? | 1 |
| Action flow matching (FM) | At a random point between `z0` and `z1`, can you name the direction? | 1 |
| Autoencoder (AE) | Can demonstrated actions be zipped into `z1` and unzipped again? | 0.5 |
| Flow Latent Alignment (FLA) | Starting from `z0`, running exactly as on the robot, do you get the right actions? | 0.25 |

**Why FLA matters.** Without it, the decoder only practises on `z1` made by the encoder. On the robot there is no encoder, only the model's own estimate of `z1`. FLA is practising under exam conditions.

```python
def losses(batch, k_steps=1):
    image, instruction, state, actions = batch
    k, v = vision(image, state)
    z0 = qformer(k, v, instruction, state)           # start, from the observation
    z1 = encoder(actions)                            # target, from the demonstration

    # FM: pick a random point on the straight line between z1 and z0
    sigma = torch.rand(len(z0))
    z_sigma = (1 - sigma[:, None]) * z1 + sigma[:, None] * z0
    target = z0 - z1                                 # the code's direction convention
    err = (velocity(z_sigma, 1000 * sigma) - target).pow(2).mean(dim=1)
    fm = (err * training_weight(sigma)).mean()       # middle of the path counts more

    ae  = (decoder(z1) - actions).abs().mean()
    fla = (decoder(rollout(velocity, z0, k_steps)) - actions).abs().mean()
    return 1.0 * fm + 0.5 * ae + 0.25 * fla          # + video loss in the real model
```

```python
for step in range(num_steps):
    loss = losses(next_batch(), k_steps=1)
    optimizer.zero_grad()
    loss.backward()                                  # gradients reach every trainable part
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    optimizer.step()
    scheduler.step()
```

Three details that are easy to miss:

* **Do not detach `z0` or `z1`.** The starting point and the target are both learned, so gradients must flow into them.
* **Use the same K in training and at run time.** The K=1 and K=2 models are separate training runs.
* **One video pass does two jobs in training.** It produces the video loss and the Q-Former's keys and values. The current frame is kept clean and is blocked from seeing future frames, so no answers leak.

### The video loss in brief

This is standard in world action models. The sketch below shows the idea; `video_dit` is a placeholder. The toy has no video loss.

```python
sigma = sample_video_sigma(B)                        # skewed toward high noise (shift 5)
noise = torch.randn_like(latents)                    # latents: [B, 48, T, 14, 28]
noisy = (1 - sigma) * latents + sigma * noise
noisy[:, :, 0] = latents[:, :, 0]                    # current frame stays clean
pred = video_dit(noisy, sigma, text_and_state)
video_loss = F.mse_loss(pred[:, :, 1:], (noise - latents)[:, :, 1:])
```

### Settings reported for LIBERO

| Setting | Value |
|---|---|
| Trained together | Video transformer, action transformer, Q-Former, state projection, action autoencoder |
| Frozen | Image compressor (VAE); text embeddings computed in advance |
| Optimizer | AdamW, betas (0.9, 0.95), weight decay 0.01 |
| Learning rate | 1e-4 down to 1e-6; 1,000-step warmup, then cosine |
| Length | 20,000 updates |
| Batch | 128 in total (8 per GPU x 2 GPUs x 8 accumulation steps) |
| Hardware | 2 NVIDIA H200 GPUs, BF16, DeepSpeed ZeRO-1 |
| Other | Gradient clipping at 1.0, seed 42 |

Source: appendix G of the paper.

## Paper versus code, and how far to trust the claims

The method matches between paper and code in its main parts, but some headline claims need context.

### Gaps you will hit when reproducing

* **No training code** in the repository yet.
* **The 55.67 ms compiled timing cannot be rerun from this release.** The compiled path in `policy.py` stops with an error when video conditioning is off, which is how both released models are set. The evaluator also turns compilation off, and no latency benchmark script is included.
* **No real-robot code.** The Franka tasks use 8 action values; the released settings use the 7 of the LIBERO simulator.
* **Python version differs:** the README says 3.10, while `docs/setup.md` and the install script use 3.11.
* **The loss normaliser is described two ways** in the paper: by latent size in one place, by action count in another. The appendix says the loss is averaged over valid action time steps, so do that.

### Claims in context

All numbers are the authors' own, from the paper, except where marked.

| Claim | What the paper's own tables also show |
|---|---|
| 2.10x faster than Fast-WAM | That is against 10-step Fast-WAM. Against 1-step Fast-WAM it is 1.12x compiled (55.67 vs 62.32 ms) and 1.06x uncompiled (62.51 vs 66.49 ms). Most of the gain comes from taking fewer steps |
| State-of-the-art success | Faster-WAM (SparseMoT) scores higher on LIBERO (98.90% vs 98.85%) and on LIBERO-Plus (73.57% vs 73.05% for K=2). Faster-WAM (DoT) is slightly faster compiled (55.28 ms) |
| Better on the real robot | 77 of 80 against 74 of 80. A three-episode gap is well within chance (Fisher exact test, p about 0.5, computed here) |
| Better on LIBERO | 1.65 points. Each policy's checkpoint was picked by its LIBERO score, so this is not a fully held-out test |
| Large LIBERO-Plus gain from FLA | The gain over Fast-WAM is large (70.80% vs 49.33%), but no experiment removes FLA to show that FLA causes it. The compact bottleneck could be doing part of the work |
| Theory: better alignment means straighter paths | These are upper bounds under stated assumptions. The paper does not measure path curvature or the alignment cost on the trained model |

### Two experiments worth running yourself

1. **Remove FLA and keep everything else.** This tests the central claim directly. The toy below does it at toy scale.
2. **Remove the action transformer** and decode `z0` straight into actions. With one token, one step and more than half of its weights unused, it is fair to ask how much this 1-billion-weight part adds.

## How to replicate it

Go in three levels. Each one is worth doing before the next.

### Level 1: Run the toy (laptop CPU)

The task is made up: an image shows a red and a blue dot, the instruction names one, and the model must output a 32-step path from the start position to that dot. It has no video loss and no pretrained parts.

```bash
pip install -e ../HaleBlocks -e ".[dev]"
hale-wam-vita-toy --config configs/vita/toy.yaml          # with FLA
hale-wam-vita-toy --config configs/vita/toy_no_fla.yaml   # without FLA
```

Each run trains for 3,000 steps (about 15 minutes on 4 cores of an Apple laptop) and writes `result.json` and `policy.pt` under `outputs/vita_toy/<name>/`. `configs/vita/toy_k2.yaml` trains with two steps.

#### Results

Mean absolute error of the actions on 2,000 held-out samples (lower is better). Always guessing the average path gives 0.325.

| Run | Seed | 1 step | 2 steps | 10 steps |
|---|---|---|---|---|
| With FLA, trained with 1 step | 0 | **0.0045** | 0.061 | 0.067 |
| With FLA, trained with 1 step | 1 | **0.0034** | 0.052 | 0.041 |
| With FLA, trained with 2 steps | 0 | 0.012 | **0.0036** | 0.025 |
| Without FLA | 0 | 0.033 | 0.031 | 0.021 |
| Without FLA | 1 | 0.189 | 0.187 | 0.183 |

What this shows, and what it does not:

* **FLA helps at the step count it was trained with.** The two 1-step runs with FLA reach 0.003 to 0.005. Without FLA the same model gets 0.033 or 0.189, depending on the seed.
* **Use the same step count in training and at run time.** With FLA, changing the number of steps costs a factor of 3 to 15.
* **Without FLA the autoencoder still works** (error 0.0024 on the true `z1`). The loss is in the last step: the flow ends close to `z1` (0.008 and 0.030 per number, where `z1` itself varies by about 0.045), and the decoder is sensitive to that small miss.
* Two seeds per setting at most, on a made-up task. This says nothing about LIBERO.

#### With FLA, the 1-step endpoint is not `z1`

This was not expected from the "better alignment" argument, so check it before relying on it.

| Seed 0, 1-step models | With FLA | Without FLA |
|---|---|---|
| Velocity error against `z0 - z1`, timestep 500 | 0.0045 | 0.0024 |
| Velocity error at timestep 990 | 0.012 | 0.0053 |
| Velocity error at timestep 1000 | 0.57 | 0.0082 |
| Action error, 1 step | 0.0047 | 0.033 |

(Root mean square per latent number; 500 samples.)

With FLA the network answers differently at the one time the 1-step sampler asks about, timestep 1000. It lands far from `z1`, on a point the decoder turns into better actions. Seed 1 and the 2-step run show the same jump. The released scheduler gives the flow-matching loss **zero weight at timestep 1000** (and 0.05 at 990, against an average of 1), so nothing but FLA shapes the network there. This is also why other step counts suffer: their first step uses the same point.

Whether the released models do this is not known. It can be measured on a released checkpoint: compare the 1-step endpoint with the action encoder's `z1`.

#### The earlier single-file toy

This package grew out of a one-file script with simpler blocks (plain attention, a residual MLP instead of the action transformer, a plain convolutional decoder). Rerun unchanged for 3,000 steps, seed 0:

| Setup | 1 step | 2 steps | 10 steps |
|---|---|---|---|
| With FLA | 0.0019 | 0.0019 | 0.0020 |
| Without FLA | 0.258 | 0.257 | 0.255 |

Without FLA its autoencoder error stayed at 0.16 for the whole run. Retraining those networks with the latents measured shows that `z0` shrinks (spread 0.37 at the start, 0.022 after 500 steps) while `z1` keeps varying (0.060). So `z0` loses most of its variation, but it is not true that both codes become constant. Why the autoencoder stalls there and not in the package was not established.

#### Tests

```bash
pytest llm_generated_tests                     # unit tests and a 120-step smoke run
git clone https://github.com/ucd-dare/VITA-WAM /some/folder/VITA-WAM
pip install einops rich
VITA_UPSTREAM=/some/folder/VITA-WAM pytest llm_generated_tests/integration/test_vita_upstream_parity.py
```

The parity tests copy this package's weights into the released classes and compare outputs on the same inputs. They cover the action encoder, the action decoder, the Q-Former at its released size (27.6 million weights), the action transformer without its text cross-attention, the training weight and the sampler. They passed against commit `63b1396`. The video transformer, VAE and text encoder are not reimplemented here, so nothing is claimed about them.

#### What the toy changes

| | Released model | Toy |
|---|---|---|
| Image and text | VAE, Wan 2.2 video transformer, text encoder | Small CNN with coordinate maps, one embedding per instruction |
| Latent / Q-Former | 512 / width 512, 4 blocks, 8 heads | 64 / width 128, 2 blocks, 4 heads |
| Decoder channels | 256, 256, 192, 128, 64 | 64, 64, 48, 32, 24 |
| Action transformer | 30 layers, width 1024; unused text layers stored | 3 layers, width 256; unused layers not built |
| Losses | video + FM + AE + FLA | FM + AE + FLA |

### Level 2: Score the released models (needs an NVIDIA GPU)

You need Linux, a GPU that supports BF16, and EGL for the simulator's graphics. Each policy file is about 12 GB, plus the Wan and text-encoder downloads. The paper timed on a 24 GB RTX 4090; I would not plan on less memory.

```bash
git clone https://github.com/ucd-dare/VITA-WAM && cd VITA-WAM
bash scripts/setup/install_libero.sh          # creates the 'vitawam' environment
conda activate vitawam
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"
export LIBERO_CONFIG_PATH="$PWD/.simulators/libero"
huggingface-cli download ucd-dare/VITA-WAM --include 'k1/*' --local-dir checkpoints

# short check first: 4 episodes
python scripts/evaluate.py libero --profile k1 \
  --checkpoint checkpoints/k1/step_020000.pt --output results/smoke --smoke

# full run: 2,000 episodes
bash scripts/evaluate.sh libero --profile k1 --num-gpus 1 \
  --checkpoint checkpoints/k1/step_020000.pt --output results/libero-k1-full
```

The reported scores to compare against:

| Model | LIBERO | LIBERO-Plus |
|---|---|---|
| K=1 | 98.85% | 70.80% |
| K=2 | 98.65% | 73.05% |

These commands follow the repository's README and setup docs. They have not been run for this guide (no GPU).

### Level 3: Train it yourself

Start from [Fast-WAM](https://github.com/yuantianyuan01/FastWAM), which VITA-WAM is built on and which does include training scripts.

- [ ] Download the `yuanty/LIBERO-fastwam` dataset (four archives).
- [ ] Reproduce plain Fast-WAM first. Its main commands are below.
- [ ] Copy in the Q-Former, action autoencoder and video key/value capture from VITA-WAM.
- [ ] Set the action transformer's input and output size to 512, and switch off its text cross-attention.
- [ ] Replace the random starting noise with `z0`, and add the AE and FLA losses.
- [ ] Set action shift to 1 and the loss weights to 1, 1, 0.5, 0.25.
- [ ] Train K=1 for 20,000 updates, then score it.

```bash
python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/fastwam.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt \
  --device cuda --dtype bfloat16
python scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4
bash scripts/train_zero1.sh 8 task=libero_uncond_2cam224_1e-4    # 8 = number of GPUs
```

Expect friction in two places. Fast-WAM's current code may differ from the snapshot the authors started from. And the VITA-WAM evaluator only accepts its own checkpoint format and model names, so you will need to save in that format or edit the checks in `policy.py` and `scripts/evaluate.py`.

If you do not have two large GPUs, shrink the video model or freeze it and train only the new parts. That is a different experiment, so do not expect the paper's numbers.

## When something goes wrong

| Symptom | Check |
|---|---|
| FLA loss stays high while FM loss is near zero | Confirm FLA is on, and check how much `z0` and `z1` vary between examples |
| FLA loss stalls while AE and FM look healthy | The exact robot state may not reach `z0` (Step 3): change only the state and see whether the actions change |
| Output is nonsense at run time but training looks fine | Step direction (sigma 1 to 0, negative step) and action de-normalisation |
| Errors much larger than the FLA loss in training | The run-time step count differs from the one FLA was trained with |
| Robot ignores the instruction | Text reaching the Q-Former; test the same image with two instructions |
| Weights fail to load | Profile (`k1` or `k2`) must match the checkpoint |

## Glossary

| Term | Plain meaning |
|---|---|
| Policy | The program that looks at the world and decides what the robot does |
| Action chunk | A short batch of future actions (here 32) produced at once |
| Proprioception | The robot's sense of its own body: hand position, finger opening |
| Latent | A list of numbers that stands for something richer, such as an image or an action chunk |
| `z0`, `z1` | The starting latent (from what is seen) and the target latent (the action code) |
| Flow matching | Training a network to point the way from a start point to a target point |
| ODE step (K) | One move along that way; fewer steps means faster answers |
| FLA | Flow Latent Alignment: grading the actions produced by the real run-time path |
| Autoencoder | A pair of networks that compress something and rebuild it |
| VAE | The image compressor used before the video transformer |
| DiT | Diffusion transformer, the network type used for video and actions |
| Q-Former | A few learned "questions" that pull a short summary out of many inputs |
| World action model | A robot policy that also learns to predict the future view during training |
| LIBERO, LIBERO-Plus | Simulated robot task benchmarks; Plus adds disturbances such as new lighting or camera angles |
| Collapse | When the learned codes stop carrying information and the losses can be fooled |
