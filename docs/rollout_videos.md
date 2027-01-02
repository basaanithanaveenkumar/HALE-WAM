# Rollout videos

Videos of a trained policy acting in the simulator. ALOHA only for now.

```bash
hale-wam-rollout-film --robot aloha --data_root outputs/data/aloha_bimanual \
    --checkpoint outputs/experiments/aloha_bimanual_bc/navik_vla_epoch2.pt \
    --tasks handover_between_grippers push_bar_with_grippers \
    --out outputs/visualizations/rollout
```

For each task it tries the evaluation scenes in order, keeps the first one the policy solves and
writes two videos (`.mp4` and `.gif`). A task with no success in `--attempts` scenes gets none.
The videos therefore show successes only; the success rate comes from `hale-wam-rollout`.

```mermaid
flowchart LR
    S[scene] --> R[EpisodeRecorder] --> E[EpisodeRecording]
    E --> M["ModelViewFilm (2x2)"]
    E --> T["TaskFilm (two cameras)"]
```

## `<task>_model_view`: the 2x2 view

| Panel | Shows |
|---|---|
| 1 Past frames | the three input frames at the model's last look, and the scene now |
| 2 Future frames | the five generated frames, with what the simulator really showed below |
| 3 Language | the instruction in, the model's greedy reply out |
| 4 Action chunk | per hand, the 16 predicted commands (orange) and the expert's (green) |

How to read panel 4:

- The paths are where the **commands** put the gripper (forward kinematics), not where it ended up.
- Ground truth is the scripted expert on the same scene **at the same step**. A policy that is only
  early or late also shows a gap.
- The model executes 8 of the 16 commands, then looks again.
- Directions are seen from the operator's side.

## `<task>_task`: the task video

Overhead and operator cameras at 620 px; the policy itself only ever sees 224 px overhead.
