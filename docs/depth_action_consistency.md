# Depth-action consistency

The world model predicts **future depth**. The action head predicts **where the arm goes**. If both
are right they describe the same movement. This loss makes them agree: if the action chunk says the
camera moves 5 cm forward, the predicted depth must show a scene that got 5 cm closer.

It is output-level consistency, not feature alignment, and the same trick as in self-supervised
depth and ego-motion learning (SfMLearner, Monodepth2), where predicted pose and depth are tied
together by view synthesis. Here the pose comes from our action head and the geometry is exact.

Beginner walkthrough with interactive figures: the project page blog post
`project-page/blog/depth-action-consistency/`. Runnable example: `examples/depth_action_consistency_demo.py`.

```mermaid
flowchart LR
    A[action head<br/>joint targets, 16 steps] -->|"forward kinematics<br/>(joint angles -> poses)"| P[camera pose at t+k]
    D[world model<br/>predicted depth at t+k] --> W["warp into today's camera<br/>(moving camera)"]
    D --> S["arm points vs predicted depth<br/>(static camera)"]
    P --> W
    P --> S
    O[observed depth now] --> W
    W --> L[residual in cm -> Huber loss]
    S --> L
    L -->|"gradient into the action head<br/>(depth detached by default)"| A
```

## What the loss does, per camera

Every camera uses the rule that fits how it is mounted (`models/kinematics/camera_rig.py`, read from
the robot model):

| Mount | Cameras | Rule | What is compared |
|---|---|---|---|
| **moving** (rides on a link) | ALOHA wrist cameras, G1 head camera | `MovingCameraConsistency`: the exact depth warp | the predicted future depth, moved into today's camera by the pose change the actions imply, against the depth observed now |
| **static** (fixed in the world) | ALOHA overhead and operator cameras, G1 world camera | `StaticCameraConsistency`: arm points from forward kinematics | where the predicted joints put the arm's surface points, against the predicted depth at those pixels |

**Moving camera.** Unproject every pixel of the predicted future depth to a 3-D point, move the
points into today's camera frame with the pose change `T`, project into today's image and compare
their depth with the observed depth there. A **consensus mask** drops pixels whose residual is far
from the image's median residual: moving objects and occlusions, which no camera motion explains
(`dynamic_threshold_cm`).

**Static camera.** The image as a whole says nothing about the action, only the arm does. Sample
points on the arm's visible meshes, place them with the predicted joint positions, project them into
the camera, and compare their distance with the predicted depth at the pixel. A point counts only if
the camera sees it: placed with the *true* future joints, its depth must match the true future depth
(`visibility_tolerance_cm`); the same consensus mask removes points that fell off the arm's outline.

## Forward kinematics instead of end-effector deltas

Our actions are **absolute joint targets**, not end-effector deltas. `models/kinematics/` turns
them into link and camera poses with differentiable forward kinematics read from the MuJoCo model
(`TorchKinematics`), so composing a chunk's steps as SE(3) transforms is not needed: the pose at
step `k` is a function of the joints at step `k`. It matches MuJoCo to 1e-15 on both robots
(tests compare against MuJoCo on every run).

## Getting the data: `hale-wam-sim-replay`

The recorded datasets contain two cameras each (ALOHA: overhead and operator view; G1: world and
head), no depth, and no camera poses. The generator is seeded, so an episode can be rebuilt:

```bash
PYTHONPATH=outputs/data/sim_code/pylib:src hale-wam-sim-replay --robot aloha \
    --source outputs/data/aloha_bimanual --out outputs/data/aloha_bimanual_replay --episodes 0:20
```

For every episode it finds the generator attempt that reproduces the recorded joint states (the
generator retries failures, so the attempt is searched), replays it with every camera recording and
writes a LeRobot dataset with **all** cameras (ALOHA: 4, G1: 2), plus:

| File | Content |
|---|---|
| `geometry/` | exact metric depth and normals per camera, in the geometry cache format (`geometry_teacher: sim`) |
| `kinematics/episode_*.npz` | full `qpos`, every camera's world pose per frame, `gravity_offset` per frame |
| `meta/cameras.json` | intrinsics, mount and body of each camera |
| `meta/kinematics.npz` | the robot's kinematic tree and arm surface points (training does not need MuJoCo) |
| `meta/replay_report.json` | the commanded-versus-realized gap per episode |

Replayed: ALOHA 20 of 20 episodes, G1 9 of 10 (episode 3 was not reproduced and is skipped).

## Dry run before training: `hale-wam-consistency-dry-run`

Feeds the loss the **true** future depth with two kinds of motion, per camera:

- **realized**: the joint positions the robot actually reached. Must be near zero; if not, a
  convention is wrong (frames, units, timing, calibration).
- **commanded**: the recorded actions: what the action head learns. Its excess over `realized` is
  the commanded-versus-realized gap that `tolerance_cm` has to cover.

Mean absolute residual in cm (ALOHA, 20 episodes; G1, 9 episodes; every 20th moment, 3 frames each):

| Dataset | Camera | Mount | realized | commanded (raw) | commanded minus gravity |
|---|---|---|---|---|---|
| ALOHA | overhead | static | 0.99 | 2.11 | 1.90 |
| ALOHA | operator view | static | 0.75 | 0.85 | 0.85 |
| ALOHA | left wrist | moving | 0.25 | 4.49 | **1.01** |
| ALOHA | right wrist | moving | 0.24 | 4.47 | **1.02** |
| G1 | world | static | 0.74 | 0.86 | 0.77 |
| G1 | head | moving | 2.06 | 4.62 | 2.76 |

Reading it:

- **The geometry and conventions are right** for ALOHA: with true depth and the realized poses the
  residual is 0.25 cm (wrist) to 1.0 cm (overhead).
- **The recorded actions include a gravity offset.** A position-controlled arm is commanded
  slightly past where it should be, to hold against gravity (`gravity torque / stiffness`). Raw,
  the true actions sit 4.5 cm from the realized wrist motion and the loss would push the action
  head *away* from them. The replay stores the offset per frame, the dataset passes it, and the
  loss subtracts it: the gap falls to 1.0 cm, the same size as the measured tracking gap (1.3 cm and
  3.4 degrees on the wrist cameras), so the default tolerance is 1.5 cm.
- **G1's head camera is the weakest** (2.06 cm realized): the camera moves little, so noise in
  the median-based mask matters more. The G1 numbers are a smaller sample (9 episodes).

## Training with it

```bash
hale-wam-train --config configs/robots/aloha_consistency_wrist.yaml      # one camera
hale-wam-train --config configs/robots/aloha_consistency_multicam.yaml   # three cameras in one model
```

| Setting (`model.consistency.`) | Default | Meaning |
|---|---|---|
| `choice` | `none` | `depth_action` (requires active `meanflow_dit` with `depth` target) or `none` |
| `weight` | 1.0 | the term is in cm squared (Huber), so 1 is already a strong pull |
| `warmup_steps`, `ramp_steps` | 2000, 2000 | weight 0 first (the depth head needs something to be consistent with), then linear up |
| `detach_depth` | true | only the action head learns from this term; `false` also trains the depth head |
| `tolerance_cm` | 1.5 | disagreement below this is free |
| `delta_cm` | 1.0 | Huber transition |
| `dynamic_threshold_cm` | 3.0 | pixels or points further than this from the median residual are dropped |
| `visibility_tolerance_cm` | 2.0 | static cameras: a point is seen when this close to the true depth |

- **Clean action.** During training the flow head sees a noisy chunk. The term uses the one-step
  clean estimate `x_t + (1 - t) v` (exact for the `data` parametrisation), converts it from model
  units back to radians and metres, and scales each sample by its flow time `t`, so noisier
  estimates count less. Keep the flow-matching and the depth losses: without them the heads could
  agree by predicting no motion.
- **Timing.** Predicted frame `f` is `(f + 1) * frame_stride` steps ahead and is commanded by chunk
  step `(f + 1) * frame_stride - 1`; frames beyond the chunk are skipped.
- **Depth source.** `data.droid.geometry_teacher: sim` (exact simulator depth, the default for these
  configs) or `da3` (DA3 labels): metric scale of DA3 was 10 to 15 percent off in our check, so a
  5 cm agreement cannot be exact with it.

### One camera or several

- **One camera per run:** `data.droid.camera: <key>`: the existing model.
- **Several cameras in one model:** `data.droid.cameras: [..]`. Frames are stacked camera-major;
  the world model gets one `<halo_world_video>` query per camera and frame, so
  `world_model.num_predict_frames` counts every camera's frames (3 cameras x 5 = 15); each camera's
  frames are anchored on that camera's last observed frame; the loss has a term per camera.
  Several cameras need targets without RGB (predicted RGB frames are chained from one frame to the
  next, which does not cross cameras).

## Short run (what is and is not shown)

`configs/robots/aloha_consistency_wrist.yaml` on one replayed episode (one episode, the left wrist camera,
the pico model), 10 epochs = 640 steps, seed 0, term off for 150 steps then ramped over 150.
Measured on 48 fixed moments of that episode (3 noise seeds), the disagreement between the camera
movement implied by the predicted actions and by the predicted depth:

| Model | mean abs disagreement |
|---|---|
| untrained | 46.6 cm |
| trained with the term | **4.1 cm** |
| floor: true depth, recorded commands minus gravity | 1.0 cm |

The logged loss is one batch of 4 per point and noisy (0.05 to 2 cm squared). **Not shown:** that
the term lowers the disagreement compared with a model trained without it (the baseline run is
still to do), nor any simulator success rate. The three-camera config (`aloha_consistency_multicam.yaml`)
ran for about 150 steps before the machine ran low on battery; it trains end to end and no numbers
are reported for it. The test suite covers one and two cameras (a moving and a static one) in a
full training step.

## Limits

- **Blind spot.** Depth alone cannot see motion parallel to a flat, fronto-parallel surface: on a
  flat wall a sideways move leaves the depth map unchanged and the loss is 0 for any sideways action
  (tested; `examples/depth_action_consistency_demo.py`). A photometric or feature term on the same
  warp would cover it; not implemented.
- It constrains only the rigid motion of the camera or arm. It says nothing about the gripper
  state, contact or what the task needs: the supervised losses carry those.
- Simulator data only (exact intrinsics, extrinsics, depth and kinematics). DROID has no camera
  calibration and is out of scope.
- Not done: ablations against a baseline with simulator success rates; consistency-based sampling at
  inference; using the term's gradient to guide the sampler.
