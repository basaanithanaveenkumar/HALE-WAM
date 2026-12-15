# GRPO on MuJoCo tasks

Group Relative Policy Optimization (Shao et al., 2024, DeepSeekMath, arXiv:2402.03300),
moved from language models to continuous control. Shared machinery:
[../rl_mujoco.md](../rl_mujoco.md).

```bash
hale-wam-rl train --config configs/rl_mujoco/grpo.yaml --env InvertedPendulum-v5
```

For a language model, a group is several answers to one prompt. Here it is `group_size`
episodes from **one starting state** (the same reset seed), which differ only because the
policy samples its actions. Each update uses `groups_per_update` starting states.

- **Advantage, `supervision: outcome`:** every step of episode `i` gets
  `(R_i - mean R) / std R` over its group, where `R` is the discounted return.
  **`process`:** every reward is normalised by its group's rewards, and step `t` gets the sum
  from `t` on (the paper's process supervision).
- **Objective:** PPO's clipped surrogate, `epochs` full-batch passes, minus
  `kl_coef * KL(pi || pi_ref)` with the k3 estimator. The reference is the initial policy, or a
  copy refreshed every `reference_update_every` updates.
- **No value network.** The group mean replaces it, at the price of `group_size` episodes per
  starting state.
- `normalize_std: false` and `length_normalize: false` give Dr. GRPO (Liu et al., 2025).

```mermaid
flowchart LR
    S["groups_per_update seeds"] --> P["group_size episodes each<br/>(same start)"] --> A["advantage = (R - group mean) / group std"] --> U["epochs x clipped surrogate - kl_coef KL(ref)"] --> S
```

| Key (`algorithm.`) | Default | Effect |
|---|---|---|
| `gamma` | 0.99 | discount inside each return |
| `group_size`, `groups_per_update` | 8, 4 | episodes per start, starts per update |
| `supervision` | outcome | `outcome` or `process` |
| `normalize_std`, `length_normalize` | true, true | GRPO; both false = Dr. GRPO |
| `epochs`, `clip_range` | 10, 0.2 | PPO-style updates |
| `kl_coef`, `reference_update_every` | 0.0, 0 | KL penalty to the reference policy |
| `entropy_coef` | 0.0 | entropy bonus |
| `policy_lr`, `max_grad_norm`, `std_eps` | 3e-4, 0.5, 1e-6 | optimizer and numerics |

A group whose episodes all score the same gives zero advantage: nothing is learned from that
start. In tasks with little randomness that is the main way GRPO wastes samples.

## Learning check (default config, seed 0, one CPU thread, Apple M4)

Mean-action return over 10 fixed evaluation episodes at the end of a short run. A random policy
scores 5.0 on InvertedPendulum-v5 and 28.9 on Hopper-v5; the bar was 3x random.

| Task | Return | Steps | Wall time |
|---|---|---|---|
| InvertedPendulum-v5 | 325 ± 83 | 100,000 | 18 s |
| Hopper-v5 | 683 ± 4 | 300,000 | 70 s |

One seed and short runs: these show that it learns, not how well it does against other
implementations or published scores.
