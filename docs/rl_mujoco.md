# On-policy RL on MuJoCo tasks (`hale-wam-rl`)

One trainer, five algorithms, any MuJoCo task: Gymnasium's suite (Hopper, HalfCheetah, Walker2d,
Ant, Humanoid, ...) and the 9 ALOHA / G1 tasks of the generated datasets. Policies see the
robot's state, not images. Each algorithm lives on its own branch for now:
`feature/rl-ppo-mujoco`, `feature/rl-grpo-mujoco`, `feature/rl-reinforce-mujoco`,
`feature/rl-a2c-mujoco`, `feature/rl-trpo-mujoco`; this page describes the shared part.

```bash
uv pip install -e '.[rl]'                       # gymnasium[mujoco]
hale-wam-rl tasks                               # every task id
hale-wam-rl train --config configs/rl_mujoco/ppo.yaml --env Hopper-v5
hale-wam-rl train --config configs/rl_mujoco/ppo.yaml --env Ant-v5 \
    --set algorithm.clip_range=0.1 train.total_steps=2000000 train.output_dir=outputs/rl_mujoco/ant
hale-wam-rl eval --checkpoint outputs/rl_mujoco/ant/final.pt
hale-wam-rl random --config configs/rl_mujoco/ppo.yaml --env Ant-v5   # baseline
```

`--env` picks the backend: `aloha/<task>` and `g1/<task>` use `hale_sim`, anything else is a
Gymnasium id. The ALOHA and G1 scenes need MuJoCo 4 and the generator code, so put the side
folder first: `PYTHONPATH=outputs/data/sim_code/pylib:src ...` (the venv's 3.3.1 cannot compile
them; Gymnasium works with both).

## How it fits together

```mermaid
flowchart LR
    Y[YAML + --set] --> C[RLConfig]
    C --> B["ENV_BACKENDS<br/>gymnasium | hale_sim"] --> P[EnvPool]
    C --> A["ALGORITHMS<br/>ppo | grpo | reinforce | a2c | trpo"]
    P --> S["StepCollector<br/>(PPO, A2C, TRPO)"]
    P --> E["EpisodeCollector<br/>(REINFORCE, GRPO)"]
    S --> A
    E --> A
    A --> T[Trainer: log, evaluate, checkpoint]
```

| Part | File |
|---|---|
| config schema and reader | `rl/mujoco/config/` |
| registries | `rl/mujoco/registry.py` |
| environments | `rl/mujoco/envs/` (`hale_sim/` for ALOHA and G1) |
| Gaussian policy, value network | `rl/mujoco/networks/` |
| observation and reward scaling | `rl/mujoco/normalization/` |
| collectors, GAE | `rl/mujoco/rollout/` |
| algorithm interface | `rl/mujoco/algorithms/on_policy_algorithm.py` |
| loop, evaluation, checkpoints | `rl/mujoco/training/` |

An algorithm is a subpackage of `rl/mujoco/algorithms/` that registers itself; the package
imports every subpackage, so adding one changes no shared file.

## Shared settings (`configs/rl_mujoco/base.yaml`)

| Key | Meaning |
|---|---|
| `env.num_envs` | environments stepped together |
| `env.max_episode_steps` | episode limit; `null` keeps the task's own (300 for ALOHA / G1) |
| `env.normalize_observation`, `clip_observation` | running mean / std per value, then clip |
| `env.normalize_reward`, `clip_reward` | divide by the std of the discounted return (step-based algorithms) |
| `network.*` | hidden sizes, activation, starting log-std, orthogonal init |
| `train.total_steps`, `seed`, `device`, `torch_threads` | run length and placement |
| `train.lr_schedule` | `constant` or `linear` to 0 |
| `train.eval_every_steps`, `eval_episodes` | deterministic (mean-action) evaluation on fixed seeds |
| `train.output_dir` | `metrics.jsonl`, `tb/`, `checkpoint.pt`, `final.pt` |

Details that matter:

- **Time limits bootstrap.** An episode cut by the time limit still gets `gamma * V(last state)`;
  only a true terminal state gets none (`rollout/advantage.py`).
- **Actions** are sampled from an unsquashed Gaussian and clipped to `[-1, 1]` by the
  environment; the log-probability is of the sampled action.
- **Evaluation** uses the mean action and the same seeds every time.

## ALOHA and G1 tasks (`env.backend: hale_sim`)

Observation: joint positions and velocities, the object's position, orientation and velocity,
both hands, the goal, object-to-goal and hand-to-grasp-point offsets (56 values for ALOHA, 86
for G1). Action: each joint target moves by up to `action_scale` rad per step; the ALOHA
grippers are set directly (-1 closed, 1 open).

Reward per step (`env.hale_sim.reward`):

    - reach * mean |hand - grasp point| - goal * |object - goal| + lift * min(height gain, lift_cap)
    - control * |a|^2 + success * [task's own success test]

The episode ends on success (`terminate_on_success`). The success test is the generator's, the
same one `hale-wam-rollout` uses. These tasks are long and need two coordinated arms; no
learning result is claimed for them, only that every algorithm runs on them.
