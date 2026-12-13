# The simulation data on Hugging Face

`outputs/data` was 14 GB on disk, but only 6.9 GB of it was data. The rest is rebuilt in minutes:
`frame_cache/` (7.5 GB of decoded frames), `teachers/` (a virtualenv for the geometry teacher),
`sim_code/` and `mujoco_menagerie/` (code checkouts) and two run logs. The data now lives on the
Hub and the caches stay on disk: a fresh machine can train without a 14 GB copy, and a reader can
look at one episode without downloading any of it.

Public repo: <https://huggingface.co/datasets/naveenkumarbasaanitha/hale-wam-data>
(dataset card: [`hf_dataset_card.md`](hf_dataset_card.md), uploaded as the repo's `README.md`).

## What is published

359 episodes, 91,432 frames, LeRobot v2.1 layout: one parquet per episode (joint states, actions,
timestamps, task index), the cameras as mp4, `meta/info.json` with the feature schema.

| folder | robot | episodes | frames | size |
|---|---|---|---|---|
| `aloha_bimanual` | ALOHA | 140 | 31,910 | 0.08 GB |
| `aloha_bimanual_replay` | ALOHA | 20 | 4,415 | 5.35 GB |
| `g1_humanoid` | Unitree G1 | 90 | 20,782 | 0.05 GB |
| `g1_humanoid_replay` | Unitree G1 | 9 | 2,113 | 1.28 GB |
| `droid_one_episode` | Franka (real, DROID) | 100 | 32,212 | 0.003 GB |
| `droid_one_episode_geometry` | Franka (real, DROID) | 1 | 166 | 0.12 GB |

1422 files in total. The replay folders are the expensive part because the simulator gave every
frame exact metric depth, normals, a validity mask and the camera pose — the labels a
future-frame world model is trained against.

## Not published (and why)

| folder | size | why not |
|---|---|---|
| `frame_cache/` | 7.5 GB | decoded frames, written on the first training run from the mp4s |
| `teachers/` | 0.06 GB | a Python virtualenv with `.pyc` files |
| `mujoco_menagerie/` | 0.08 GB | a vendored checkout of the robot meshes (`ext_pkgs` submodule) |
| `sim_code/` | 0.05 GB | generated simulator source, rebuildable from the data generator |
| `*.log` | 32 KB | run logs |

## What is left on disk

The six published folders were deleted after the upload was verified, which is the point of putting
them on the Hub: `outputs/data` went from 14 GB to 7.7 GB, and the 6.3 GB that left is exactly the
part that can be downloaded again. The caches stayed, because they are not on the Hub and a training
run would only have to rebuild them:

* `frame_cache/aloha_bimanual`, `frame_cache/g1_humanoid` still hold decoded frames of the deleted
  folders, so a first training run after a restore skips the mp4 decode;
* `teachers/`, `mujoco_menagerie/`, `sim_code/` and the two logs were never part of the dataset.

## Stream it

Nothing is downloaded until a row is read. The tabular part streams from the Hub through
`datasets`:

```bash
python - <<'PY'
from datasets import load_dataset

files = "hf://datasets/naveenkumarbasaanitha/hale-wam-data/aloha_bimanual/data/chunk-000/*.parquet"
ds = load_dataset("parquet", data_files=files, streaming=True, split="train")
for row in ds.take(2):
    print(row["episode_index"], row["observation.state"][:4], row["action"][:4])
PY
```

Measured on this machine (2026-12-13, cold cache, from the public repo):

```
import datasets        0.3 s
load_dataset (plan)    4.4 s     # lists the 140 parquet files, fetches no rows
first row              0.4 s     # downloads one parquet shard (0.05 MB)
three rows total       4.7 s
```

The 4.4 s is the one-off file listing; after that a row costs a range request. Reading the header of
one 0.36 MB camera clip took 1.7 s cold and 0.5 s warm.

One camera clip can be read on its own; a range request returns the first bytes without fetching
the file:

```python
from huggingface_hub import HfFileSystem

fs = HfFileSystem()
path = ("datasets/naveenkumarbasaanitha/hale-wam-data/aloha_bimanual/videos/chunk-000/"
        "observation.images.exterior_image_1_left/episode_000000.mp4")
with fs.open(path, "rb") as f:
    f.read(64)
```

The parquet stream carries paths and joint values, not pixels: a loader that needs frames fetches
the mp4 for the episode it is reading. `datasets` has no LeRobot video decoder, so the frames still
go through the repository's own video reader.

## Restore it locally

```bash
hf download naveenkumarbasaanitha/hale-wam-data --repo-type dataset \
    --include "aloha_bimanual/*" --include "aloha_bimanual_replay/*" --local-dir outputs/data
```

Repo paths mirror `outputs/data`, so `data_root: outputs/data/aloha_bimanual` works unchanged
afterwards (`configs/aloha_bimanual_bc.yaml`, `configs/g1_humanoid_bc.yaml`).

## Upload it again

`examples/hub_dataset_upload.py` is the script that produced the repo. It publishes the six
folders by allow-pattern (no 6.9 GB staging copy) and the card:

```bash
python examples/hub_dataset_upload.py            # dry run: folders, files, bytes
python examples/hub_dataset_upload.py --push     # create the repo, upload, then the card
```

An interrupted upload resumes when the same command is re-run (`hf upload` reports
`1,150 committed in 4 commit(s)` and continues). The card is `docs/hf_dataset_card.md`, so the repo
stays described even with `outputs/data` emptied.

## Limits

* The six folders are copies of local runs, not a curated benchmark: the task mix, seeds and
  episode lengths are whatever the scripted expert happened to produce.
* `droid_one_episode` is a 100-episode slice of DROID (CC BY 4.0) and keeps that licence; the
  simulation folders are MIT. See the card for the split.
* There is no train/validation split beyond `meta/info.json`'s `splits` field, and no evaluation
  episodes: `docs/behaviour_cloning.md` describes how evaluation scenes are generated.
