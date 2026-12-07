# Bimanual RL: behaviour cloning, then PPO

Both ALOHA arms pick a bar off the left stand and place it on the right stand, in MuJoCo on CPU.
The reward is sparse: 1 when the bar rests on the goal stand and both grippers have let go.

This module (`Halo_VLA.rl.bimanual`) is separate from the HALE-WAM model and shares no weights
with it.

## How it fits together

```mermaid
flowchart LR
    sim[sim: scene, env, IK]
    subgraph BC [data generation and behaviour cloning]
        datagen[datagen: scripted expert] -->|demos.npz| bc[bc: BCTrainer]
    end
    subgraph RL [simulation and RL training]
        rollout[rollout: worker processes] -->|episodes| ppo[ppo: PPOTrainer]
        ppo -->|new weights| rollout
    end
    sim --> datagen
    sim --> rollout
    bc -->|bc.pt| ppo
    ppo -->|rl.pt| eval[evaluation on fixed seeds]
    bc -->|bc.pt| eval
```

| Folder | Job |
|---|---|
| `sim/` | Scene, arms, inverse kinematics, environment. Used by both sides. |
| `datagen/` | Scripted expert and demo collection, for behaviour cloning only. |
| `bc/` | Trains the actor on the demos and warm-starts the critic. No simulator needed. |
| `policy/` | Actor, critic and checkpoint file. |
| `rollout/` | Runs the policy in simulation, in parallel; evaluation. |
| `ppo/` | GAE and clipped PPO. |
| `config/` | Schema of `configs/rl/*.yaml`. |

## Setup

Run from the repository root.

```bash
python3 -m venv .venv && source .venv/bin/activate   # skip if you already have the project venv
# hale-blocks is not on PyPI, so install it from git first
pip install "hale-blocks @ git+https://github.com/basaanithanaveenkumar/HaleBlocks.git@refactor/production-spec"
pip install -e '.[rl]'

# The ALOHA robot model (only that folder is downloaded; it is git-ignored)
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
git -C mujoco_menagerie sparse-checkout set aloha
```

With `uv`, `uv sync --extra rl` does both installs, using the git source in `pyproject.toml`.

Licences: MuJoCo is Apache-2.0. The ALOHA model in `mujoco_menagerie/aloha` is BSD-3-Clause
(Trossen Robotics), so it is downloaded and not committed.

## Run

```bash
hale-wam-bimanual demos                                     # 1. scripted demos for BC
hale-wam-bimanual bc                                        # 2. behaviour cloning -> bc.pt
hale-wam-bimanual eval --ckpt outputs/bimanual/bc.pt --workers 4   # 3. score the BC policy
hale-wam-bimanual rl --workers 4                            # 4. PPO from bc.pt -> rl.pt
hale-wam-bimanual eval --ckpt outputs/bimanual/rl.pt --workers 4   # 5. score the RL policy
```

If the command is not found, use `python -m Halo_VLA.cli.bimanual` instead. Step 4 also prints
the before and after scores on the same evaluation episodes.

For a quick check that every stage works, add `--config configs/rl/bimanual_smoke.yaml`. Its
policy is not meaningful.

## Settings

Edit `configs/rl/bimanual.yaml`, or make a file that starts with `inherits: bimanual.yaml` and
overrides some keys, then pass it with `--config`.

| Key | Meaning |
|---|---|
| `datagen.episodes` | Successful demos to keep |
| `datagen.noise` | Execution noise; labels stay clean, so BC sees recoveries |
| `env.start_offset` | How far the bar's start position varies (m) |
| `ppo.workers` | Rollout processes |
| `ppo.critic_warmup` | Iterations in which only the critic learns |
| `scene.*` | Stand and bar geometry |

## Tests

```bash
python -m pytest llm_generated_tests/rl
```

The integration tests are skipped when MuJoCo or the ALOHA model is missing.
