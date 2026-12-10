# REINFORCE on MuJoCo tasks

The Monte-Carlo policy gradient (Williams, 1992). Shared machinery:
[../rl_mujoco.md](../rl_mujoco.md).

```bash
hale-wam-rl train --config configs/rl_mujoco/reinforce.yaml --env InvertedPendulum-v5
```

Play `episodes_per_update` complete episodes, then take one gradient step on

    L = -mean( log pi(a_t|s_t) * (G_t - b(s_t)) ) - entropy_coef H

- `G_t` is the discounted return from step `t` on (`reward_to_go: true`) or of the whole
  episode (`false`, the textbook form, noisier).
- `b` is the baseline: `none`, `moving_average` (a running mean of past returns, updated after
  use) or `value` (a learned `V(s)`, fitted to `G_t` after every update).

No bootstrapping: an episode cut by the time limit is treated as finished. Rewards are not
scaled (`env.normalize_reward` does not apply); advantage normalisation keeps steps sized.

```mermaid
flowchart LR
    E[episodes_per_update episodes] --> G["returns G_t"] --> B["subtract baseline<br/>none | moving average | V(s)"] --> U[one gradient step] --> E
    B -.-> V[fit V to G_t]
```

| Key (`algorithm.`) | Default | Effect |
|---|---|---|
| `gamma` | 0.99 | discount |
| `episodes_per_update` | 16 | batch size, in episodes |
| `reward_to_go` | true | return after each step vs whole-episode return |
| `baseline` | value | `none`, `moving_average`, `value` |
| `baseline_momentum` | 0.9 | `moving_average` only |
| `normalize_advantage` | true | per update |
| `entropy_coef` | 0.0 | entropy bonus |
| `policy_lr`, `max_grad_norm` | 5e-4, 1.0 | policy step |
| `value_lr`, `value_epochs`, `value_minibatch_size` | 1e-3, 5, 64 | `value` baseline fit |

`env.num_envs` (4 in `reinforce.yaml`) is how many episodes are played side by side.

## Learning check (default config, seed 0, one CPU thread, Apple M4)

Mean-action return over 10 fixed evaluation episodes at the end of a short run. A random policy
scores 5.0 on InvertedPendulum-v5 and 28.9 on Hopper-v5; the bar was 3x random.

| Task | Return | Steps | Wall time |
|---|---|---|---|
| InvertedPendulum-v5 | 252 ± 69 | 100,000 | 18 s |
| Hopper-v5 | 686 ± 3 | 300,000 | 80 s |

One seed and short runs: these show that it learns, not how well it does against other
implementations or published scores.
