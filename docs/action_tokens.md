# Discrete action tokens (RT-2 style)

The flow-matching head outputs continuous actions. The alternative, from RT-1 / RT-2
(Brohan et al., 2023), is to cut every action value into `bins` equal bins and let the
language decoder write one token per value. This page covers the tokenizer and the
pipeline that writes the ground-truth tokens; the model side is in its own pull request.

```bash
hale-wam-action-tokens --data_root outputs/data/aloha_bimanual outputs/data/g1_humanoid \
    outputs/data/droid_one_episode            # --bins 256 --low_quantile 0.01 --high_quantile 0.99
```

```mermaid
flowchart LR
    P["data/chunk-*/episode_*.parquet<br/>action [T, D]"] --> F["fit: 1st / 99th percentile<br/>per value"]
    F --> J[meta/action_tokens.json]
    F --> E["encode every frame"] --> N["action_tokens/chunk-*/episode_*.npy<br/>uint8 [T, D]"]
    E --> R[meta/action_tokens_report.json]
```

## Tokenizer (`action_tokens/action_tokenizer.py`)

- Value `d` is clipped to `[low_d, high_d]`, the 1st and 99th percentile of that value over
  the whole dataset, then token `k = floor((a - low) / width)` with `width = (high - low) / bins`.
  The top edge belongs to the last bin.
- Token `k` decodes to the centre of its bin, so inside the bounds the error is at most half a
  bin. Clipped values (about 2% at the default quantiles) lose more.
- Works for any number of values per step: one tokenizer per dataset, fitted on that robot.
- A value that never moves (G1's legs: the pelvis is fixed) gets a tiny range and always the
  same token.

## Files written

| File | Content |
|---|---|
| `meta/action_tokens.json` | `scheme`, `bins`, `low [D]`, `high [D]` |
| `action_tokens/chunk-XXX/episode_XXXXXX.npy` | tokens `[T, D]`, `uint8` up to 256 bins, row `t` = parquet row `t` |
| `meta/action_tokens_report.json` | per value: half bin, mean / max error, max error in range, clipped share |

Episodes listed in `meta/info.json` but missing on disk are reported and skipped.

## Measured on our datasets (256 bins, 1st-99th percentile)

| Dataset | Episodes | Frames | Values | Largest half bin | Clipped per value |
|---|---|---|---|---|---|
| ALOHA bimanual | 140 | 31,910 | 14 | 3.0e-3 rad | 0-2.0% |
| G1 humanoid | 90 | 20,782 | 29 | 3.8e-3 rad | 0-2.0% (legs constant) |
| DROID, one episode | 1 of 100 listed | 166 | 7 | 1.9e-3 | 1.2-2.4% |

Inside the bounds every value is within half a bin (below 0.004 rad). The mean error of a few
joints, for example ALOHA's wrist rotation (3.3e-3 rad), is larger than half a bin because of
the clipped 2%; widen the quantiles if the extremes of motion matter.

## In the model (`model.action.decoding`)

| `decoding` | Trained | Inference |
|---|---|---|
| `flow` (default) | flow-matching head | flow head; vocabulary and checkpoints unchanged |
| `tokens` | action tokens through the language loss; the flow head is not trained | constrained greedy decoding of tokens |
| `both` | both, sharing the decoder | either: `hale-wam-rollout --decoding flow \| tokens` |

```bash
hale-wam-action-tokens --data_root outputs/data/aloha_bimanual   # once per dataset
hale-wam-train --config configs/robots/aloha_bimanual_tokens.yaml        # decoding: both
hale-wam-rollout --robot aloha --decoding tokens --checkpoint ... --data_root outputs/data/aloha_bimanual --out ...
```

- **Vocabulary.** With tokens the vocabulary grows by `token_bins` tokens `<act_0>` ...
  `<act_255>`, ids 49156 to 49411, right after the four custom tokens
  (`action_tokens/action_token_vocab.py`). Every tokenizer is checked to give them exactly
  these ids. Not available with `llm_backbone`.
- **Ground truth in the reply.** The assistant reply becomes
  `Executing: <task> <halo_world_video> x5 <halo_action> <act_..> x (steps x D)`: the tokens of
  the next `token_steps` actions (16 by default), step by step, value by value. The last action
  is repeated past the end of an episode. They are labelled, so the existing language loss
  learns them, with no extra loss term.
- **Length.** ALOHA adds 16 x 14 = 224 tokens (prompt 319 in total), G1 16 x 29 = 464 (573).
  `configs/*_tokens.yaml` set `data.max_seq_len` to 400 and 640. A sample whose tokens would be
  cut raises an error instead of training on half a chunk.
- **Decoding** (`inference/action_token_decoder.py`) cuts the prompt after `<halo_action>` and
  takes the most likely of the 256 action tokens `steps x D` times, so the output always
  decodes. There is no key-value cache, so a chunk costs `steps x D` forward passes
  (224 for ALOHA).
- **Units.** The tokens encode the recorded actions, not the normalised ones, so decoding gives
  joint targets directly.

```mermaid
flowchart LR
    P["prompt ... &lt;halo_action&gt;"] --> D[decoder]
    D --> F["flow head (flow / both)"]
    D --> T["next-token logits, restricted to &lt;act_0..255&gt;"] --> G["greedy x steps x D"] --> B[bins] --> A["ActionTokenizer.decode -> joint targets"]
```

## Short training check (ALOHA, 2026-12-11)

`configs/robots/aloha_bimanual_tokens.yaml` (`decoding: both`, the 22M pico model) trained from scratch
on 10 episodes for 1 epoch: 573 steps of batch 4 on an Apple M4 GPU, 82 minutes. Measured on 64
moments from those episodes and 64 from held-out episodes 130-139:

| | Untrained | Trained, train episodes | Trained, held-out |
|---|---|---|---|
| cross-entropy on action tokens | 10.97 | 5.11 | 5.31 |
| exact bin (teacher forcing) | 0.3% | 9.4% | 7.6% |
| within 2 bins | 2.0% | 9.7% | 8.1% |
| decoded chunk, mean error vs recorded (8 moments) | - | 0.52 rad | 0.53 rad |
| holding the first recorded target, same moments | - | 0.017 rad | 0.023 rad |

What this shows: the token path trains end to end, the loss falls (most of it within the first
225 steps, then it levels off near 5.1, just under the 5.55 of guessing uniformly among 256 bins),
and constrained decoding always returns in-range actions. What it does not show: useful actions.
"Within 2 bins" is barely above "exact bin", so the model has mostly learned frequent bins (the
clipped ends, the gripper states), not where a joint is going, and its chunks are about 25 times
worse than standing still. The flow head reached 15/70 in the simulator only after about 16,000
steps on all 140 episodes; the token path needs a comparable run before its rollouts mean
anything.
