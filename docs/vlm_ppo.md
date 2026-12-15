# PPO with a vision-language reward

PPO (proximal policy optimisation) needs a number per step that says how well the robot is
doing. This page describes `hale-wam-vlm-ppo`, which reads that number from a
vision-language model (VLM) instead of hand-coded reward terms, and the fidelity probe that
checks the model before the policy is trained on it.

```bash
hale-wam-vlm-ppo all --config configs/rl/vlm_ppo.yaml
# ground-truth control, no VLM (same pipeline; the reward is the simulator height)
hale-wam-vlm-ppo all --config configs/rl/vlm_ppo_sim_height.yaml
# tiny end-to-end check
hale-wam-vlm-ppo all --config configs/rl/vlm_ppo_smoke.yaml
```

## Why

The hand-shaped reward has six terms (`reach`, `goal`, `lift`, `lift_cap`, `success`,
`control`). Each new task means new thresholds and new weights, and a mistake in one term
sends the policy after the wrong behaviour. A VLM reward replaces all of that with one
question: *"How high is the orange bar, from 0 to 9?"* The cost is a new failure mode —
a model that answers plausibly but does not track the task. The pipeline therefore
**measures the judge before it trains on it**.

## The four stages

```mermaid
flowchart LR
    P[1. pretrain<br/>behaviour cloning] --> F[2. probe<br/>Spearman + AUC]
    F --> T[3. train<br/>PPO on judge scores]
    T --> V[4. visualise<br/>training curve, reward film, fidelity]
```

1. **pretrain** — a scripted expert lifts the bar; the trunk and actor are cloned from
   those episodes. The expert is deliberately hesitant (`pretrain.demo_lift`), so the
   policy starts below the good behaviour.
2. **probe** — the judge scores frames from a taller lift (`JudgeFidelity.LIFT = 0.15 m`)
   and is compared with the simulator's true rise using Spearman's rank correlation and
   AUC (chance that a lifted frame outscores a resting one; 0.5 = coin flip).
3. **train** — the trunk is frozen; only the actor and critic learn. The judge is queried
   every `judge.every_steps` steps and its score is the reward of those steps.
4. **visualise** — `results.json`, `fidelity.json`, `before.npz` / `after.npz`,
   `reward_film.gif`, `training.png`, `fidelity.png`.

An A/B evaluation on the same seeds runs before and after PPO, so the reported change is
paired, not a comparison across runs.

## Reward judges

`REWARD_JUDGES` (`src/Halo_VLA/rl/vlm_ppo/reward/`) maps a config name to a class:

| `judge.name` | Reward | Notes |
|---|---|---|
| `vlm_rating` | expected digit 0–9, divided by 9 | smooth; uses the whole answer distribution, not only the likeliest digit |
| `vlm_yes_no` | P("yes") / (P("yes") + P("no")) | good for a binary milestone such as "is the bar lifted?" |
| `sim_height` | clipped simulator height | ground-truth control; no model |

Adding a judge is one class plus `REWARD_JUDGES.register_module(name=...)`. Importing
`Halo_VLA.rl.vlm_ppo.reward` registers the built-ins.

## Manipulation tasks (`MANIPULATION_TASKS`)

All RL/BC pipelines and visualizers talk to the abstract [`ManipulationTask`](../src/Halo_VLA/simulation/tasks/manipulation_task.py) interface rather than a specific robot scene:

| `task.kind` | Class | Description |
|---|---|---|
| `lift` | `LiftTask` | Approach, grasp, and lift the orange bar vertically above the start post (80 steps, `LiftExpert`). |
| `transfer` | `TransferTask` | Grasp, lift, carry `+12 cm` across to the goal stand, lower, and release (135 steps, `ScriptedExpert`). |

Adding a new task is one subclass of `ManipulationTask` decorated with `@MANIPULATION_TASKS.register_module(name="my_task")`: implement `state_dim`, `act_dim`, `max_steps`, `success_threshold`, `model`, `data`, `reset`, `step`, `state`, `render`, `new_renderer`, `progress`, `prepare_expert`, and `expert_action`, then select `task: {kind: my_task}` in YAML without touching the pipeline, trunk sizing, collector, or rollout visualizer.

## Judge models

The model id is resolved through `VLM_MODELS` (`reward/vlm_models.py`), so a config can
name a short alias; a full Hub id also works, so a new model needs no code change.

| Alias | Hub id | Notes |
|---|---|---|
| `lfm3_vl_2b` | `LiquidAI/LFM3-VL-2B` | **default**; 1.9B total, 164M vision encoder, on-device speed, `trust_remote_code=True` |
| `qwen2_5_vl_3b` | `Qwen/Qwen2.5-VL-3B-Instruct` | used for the fidelity numbers below |
| `smolvlm2_256m` | `HuggingFaceTB/SmolVLM2-256M-Video-Instruct` | light, but its yes/no was flat in the probe; not recommended |

`VlmModel` does **not generate text**. One forward pass per image gives the probability of
each allowed first word (`yes`/`no`, or the digits `0`–`9`), which is faster than writing a
sentence and needs no parsing. On CPU it runs in float32; on a GPU, float16.

## Measured fidelity

Measured on ALOHA lifting episodes with `Qwen/Qwen2.5-VL-3B-Instruct`, comparing the
judge's score with the simulator's bar height:

| Camera | Question | Spearman | AUC | Score range |
|---|---|---|---|---|
| wrist | "Is the robot gripper holding the bar?" | 0.461 | 0.812 | 0.664–0.859 |
| exterior | "Is the bar lifted off the table?" | 0.528 | 0.874 | 0.051–0.073 |
| exterior | "Is the robot holding the bar?" | −0.262 | 0.523 | 0.054–0.073 |

Two lessons:

- The **question and camera matter more than the model**. A question the model can answer
  from the view (gripper in the wrist camera) ranks frames well; a question it cannot see
  from the fixed camera produces a near-constant score and a useless reward.
- **A flat score is detectable before training.** The probe prints the score range; if it
  is narrow, stop and change the question or the camera.

## Limits

- No closed-loop run with `LFM3-VL-2B` has been measured yet; a smoke probe loads the model
  end to end (8 frames), but the table above is from `Qwen2.5-VL-3B`.
- A VLM reward is roughly 30 ms per query on an Apple M4 GPU, versus ~4,500 simulator
  reward evaluations per second. The judge is queried every `judge.every_steps` steps for
  that reason; a per-step VLM reward would dominate the run time.
- Score hacking is possible: the policy optimises the *model's answer*, not the task. The
  fidelity probe, the held-out A/B seeds and the ground-truth `sim_height` control are the
  safeguards. Read `sim_height` and the VLM judge side by side before trusting a gain.
- The task here is a single lifting scene. Transfer to other manipulation tasks is untested.

## Tests

```bash
PYTHONPATH=src pytest tests/ai_generated/rl/vlm_ppo -q
```

The tests use a fake VLM and a `sim_height` control, so they need no model download.
