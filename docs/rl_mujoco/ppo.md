# PPO on MuJoCo tasks

Proximal Policy Optimization (Schulman et al., 2017, arXiv:1707.06347), clipped-objective
version. Shared machinery: [../rl_mujoco.md](../rl_mujoco.md).

```bash
hale-wam-rl train --config configs/rl_mujoco/ppo.yaml --env HalfCheetah-v5
```

Each update: collect `n_steps` per environment, compute GAE advantages once, then run `epochs`
passes of shuffled minibatches on

    L = -mean(min(r A, clip(r, 1 - clip_range, 1 + clip_range) A)) - entropy_coef H + value_coef L_V

with `r = pi_new(a|s) / pi_old(a|s)`. The clip removes any gain from moving the ratio outside
the range, so many gradient steps on one rollout stay safe.

```mermaid
flowchart LR
    C[collect n_steps x num_envs] --> G[GAE advantages, returns]
    G --> E["epochs x minibatches:<br/>clipped surrogate + value loss"]
    E -->|approx KL > 1.5 target_kl| S[stop early]
    E --> C
```

| Key (`algorithm.`) | Default | Effect |
|---|---|---|
| `gamma` | 0.99 | discount |
| `n_steps` | 2048 | steps per environment per rollout |
| `gae_lambda` | 0.95 | bias/variance of the advantage (1 = Monte Carlo) |
| `epochs` | 10 | passes over each rollout |
| `minibatch_size` | 64 | steps per gradient step |
| `clip_range` | 0.2 | trust region of the probability ratio |
| `clip_range_value` | null | also clip value changes |
| `value_coef`, `entropy_coef` | 0.5, 0.0 | loss weights |
| `policy_lr`, `value_lr`, `adam_eps` | 3e-4, 3e-4, 1e-5 | Adam |
| `max_grad_norm` | 0.5 | gradient clipping, each network |
| `normalize_advantage` | true | per minibatch |
| `target_kl` | null | stop the epochs early when the policy moved too far |

Logged: `policy_loss`, `value_loss`, `entropy`, `clip_fraction`, `approx_kl`,
`explained_variance`, `std`, and the training `episode_return`.

## Learning check (default config, seed 0, one CPU thread, Apple M4)

Mean-action return over 10 fixed evaluation episodes at the end of a short run. A random policy
scores 5.0 on InvertedPendulum-v5 and 28.9 on Hopper-v5; the bar was 3x random.

| Task | Return | Steps | Wall time |
|---|---|---|---|
| InvertedPendulum-v5 | 1000 (the maximum) | 50,000 | 44 s |
| Hopper-v5 | 1278 ± 2 | 200,000 | 115 s |

One seed and short runs: these show that it learns, not how well it does against other
implementations or published scores.
