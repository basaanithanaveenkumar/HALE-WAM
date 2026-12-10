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
