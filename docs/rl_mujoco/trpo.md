# TRPO on MuJoCo tasks

Trust Region Policy Optimization (Schulman et al., 2015, arXiv:1502.05477), with GAE advantages
as in the GAE paper's MuJoCo experiments. Shared machinery: [../rl_mujoco.md](../rl_mujoco.md).

```bash
hale-wam-rl train --config configs/rl_mujoco/trpo.yaml --env Walker2d-v5
```

Each update solves

    maximise  E[ pi_new(a|s) / pi_old(a|s) * A ]   subject to   mean KL(pi_old || pi_new) <= max_kl

1. `g` = gradient of the surrogate.
2. Conjugate gradient (`cg_iterations`) solves `F x = g`, where `F` is the Fisher matrix,
   available only as Fisher-vector products (the Hessian of the KL, plus `cg_damping`).
3. The step `x * sqrt(2 max_kl / x^T F x)` reaches the KL bound under the quadratic model.
4. A line search shrinks it by `line_search_shrink` until the real KL is within `max_kl` and
   the surrogate improves by at least `accept_ratio` of the predicted gain; if no step passes,
   the policy is left unchanged (`step_accepted` = 0).
5. The value network is fitted separately with Adam (`value_epochs` over minibatches).

```mermaid
flowchart LR
    C[collect n_steps] --> G[GAE] --> D["CG: x = F^-1 g"] --> S[scale to max_kl] --> L[line search] --> V[fit value] --> C
```

| Key (`algorithm.`) | Default | Effect |
|---|---|---|
| `gamma`, `gae_lambda` | 0.99, 0.95 | discount and advantage |
| `n_steps` | 1024 | steps per environment per update |
| `max_kl` | 0.01 | trust-region size |
| `cg_iterations`, `cg_damping` | 10, 0.1 | the solve |
| `line_search_steps`, `line_search_shrink`, `accept_ratio` | 10, 0.8, 0.1 | the line search |
| `entropy_coef` | 0.0 | entropy bonus in the surrogate |
| `normalize_advantage` | true | per update |
| `value_lr`, `value_epochs`, `value_minibatch_size` | 1e-3, 10, 64 | value fit |
| `max_grad_norm` | 0.5 | value network gradient clipping |

Logged: `surrogate`, `improvement`, `kl`, `step_accepted`, `value_loss`, `std`.

## Learning check (default config, seed 0, one CPU thread, Apple M4)

Mean-action return over 10 fixed evaluation episodes at the end of a short run. A random policy
scores 5.0 on InvertedPendulum-v5 and 28.9 on Hopper-v5; the bar was 3x random.

| Task | Return | Steps | Wall time |
|---|---|---|---|
| InvertedPendulum-v5 | 1000 (the maximum) | 100,000 | 40 s |
| Hopper-v5 | 1069 ± 14 | 300,000 | 150 s |

One seed and short runs: these show that it learns, not how well it does against other
implementations or published scores.
