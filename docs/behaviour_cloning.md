# Behaviour cloning on the generated ALOHA and G1 demonstrations

Supervised learning from scripted-expert episodes, in the normal world-action-model mode. No reinforcement
learning and no language dreaming.

```mermaid
flowchart LR
    O["3 past frames<br/>joint state<br/>instruction"] --> M[NavikVLM]
    M --> A["next 16 joint targets<br/>(flow matching)"]
    M --> F["5 future frames<br/>(MeanFlow DiT)"]
    M --> T[instruction text]
    A --> R["simulator rollout:<br/>execute 8, look again"]
```

## Data

The episodes are published on the Hub (see [Dataset on the Hub](hf_dataset.md)); restore them to
`outputs/data` with `hf download` before running the configs below.

LeRobot v2.1, 224 px, 15 fps, two cameras per robot. Training uses `exterior_image_1_left` only
(ALOHA: overhead; G1: third person). The second camera (ALOHA: front; G1: head) is recorded but unused.

## Dataset options (`data.droid`, all off by default)

| Option | Why |
|---|---|
| `normalize` | grippers move by centimetres, arm joints by radians; statistics in `meta/joint_stats.json` |
| `frame_cache_dir` | decoded frames on disk instead of about 19 GB in every loader worker |
| `all_moments` | include the first moments, where a rollout starts with no history |

## Run

```bash
hale-wam-train --config configs/robots/aloha_bimanual_bc.yaml      # or g1_humanoid_bc.yaml
hale-wam-rollout --robot aloha --data_root outputs/data/aloha_bimanual \
    --checkpoint outputs/experiments/aloha_bimanual_bc/navik_vla_epoch2.pt \
    --out outputs/experiments/aloha_bimanual_bc/rollout
```

The rollout needs the dataset generator code (`code_and_configs.zip`, `--sim_dir`), the `ext_pkgs/mujoco_menagerie`
submodule with `aloha` and `unitree_g1` (`--menagerie_dir`, the default) and MuJoCo 4.1 on `PYTHONPATH`; older releases do not
compile these scenes. With MuJoCo 4.1 on macOS, replaying recorded ALOHA actions reproduces the recorded joint
states and succeeds. Evaluation scenes use new seeds and only those the scripted expert can solve.

To watch the policy, see [rollout_videos.md](rollout_videos.md).
