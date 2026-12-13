# A2C on MuJoCo tasks

Advantage Actor-Critic: the synchronous form of A3C (Mnih et al., 2016, arXiv:1602.01783).
Shared machinery: [../rl_mujoco.md](../rl_mujoco.md).

```bash
hale-wam-rl train --config configs/rl_mujoco/a2c.yaml --env Walker2d-v5
```

Every `n_steps` steps of each of `num_envs` environments, one gradient step on

    L = -mean(log pi(a|s) A) - entropy_coef H + value_coef * 0.5 (V(s) - R)^2

where `R` is the n-step return bootstrapped from `V` and `A = R - V(s)` (`gae_lambda: 1`), or
GAE with a lower `gae_lambda`. Unlike PPO each sample is used once, so the parallel
environments are what keeps a batch from being one correlated stretch of one episode.

```mermaid
flowchart LR
    C["collect n_steps x num_envs<br/>(e.g. 8 x 8)"] --> R[n-step returns, advantages] --> U[one gradient step] --> C
```

| Key (`algorithm.`) | Default | Effect |
|---|---|---|
| `gamma` | 0.99 | discount |
| `n_steps` | 8 | steps per environment per update |
| `gae_lambda` | 1.0 | 1 = n-step advantage; lower = GAE |
| `value_coef`, `entropy_coef` | 0.5, 0.0 | loss weights |
| `policy_lr`, `value_lr` | 7e-4 | learning rates |
| `optimizer` | rmsprop | `rmsprop` (paper) or `adam` |
| `rmsprop_alpha`, `optimizer_eps` | 0.99, 1e-5 | optimizer settings |
| `max_grad_norm` | 0.5 | gradient clipping, each network |
| `normalize_advantage` | false | per update |

`env.num_envs` (8 in `a2c.yaml`) matters more here than for the other algorithms.

## Learning check (default config, seed 0, one CPU thread, Apple M4)

Mean-action return over 10 fixed evaluation episodes at the end of a short run. A random policy
scores 5.0 on InvertedPendulum-v5 and 28.9 on Hopper-v5; the bar was 3x random.

| Task | Return | Steps | Wall time |
|---|---|---|---|
| InvertedPendulum-v5 | 1000 (the maximum) | 100,000 | 15 s |
| Hopper-v5 | 592 ± 14 | 300,000 | 59 s |

One seed and short runs: these show that it learns, not how well it does against other
implementations or published scores.
