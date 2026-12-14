# The simulation data on Hugging Face

`outputs/data` was 14 GB on disk, but only 6.9 GB of it was data. The rest is rebuilt in minutes:
`frame_cache/` (7.5 GB of decoded frames), `teachers/` (a virtualenv for the geometry teacher),
`sim_code/` and `mujoco_menagerie/` (code checkouts) and two run logs. The data now lives on the
Hub and the caches stay on disk: a fresh machine can train without a 14 GB copy, and a reader can
look at one episode without downloading any of it.

Public combined archive: <https://huggingface.co/datasets/naveenkumarbasaanitha/hale-wam-data>
(dataset card: [`hf_dataset_card.md`](hf_dataset_card.md), uploaded as the repo's `README.md`).

## Per-robot streaming datasets (default for training)

Each robot has its own public Parquet streaming dataset with `pretrain` (60%), `midtrain` (25%), and `finetune` (15%) splits and embedded JPEG camera frames (`examples/publish_robot_datasets.py`):

| robot | public repo | action / state dim | splits |
|---|---|---|---|
| ALOHA | <https://huggingface.co/datasets/naveenkumarbasaanitha/hale-wam-aloha> | 14 | `pretrain`, `midtrain`, `finetune` |
| Unitree G1 | <https://huggingface.co/datasets/naveenkumarbasaanitha/hale-wam-g1> | 29 | `pretrain`, `midtrain`, `finetune` |
| Franka (DROID) | <https://huggingface.co/datasets/naveenkumarbasaanitha/hale-wam-droid> | 7 | `pretrain`, `midtrain`, `finetune` |

Train directly by streaming without local copies (`configs/aloha_pretrain.yaml`, `configs/aloha_midtrain.yaml`, `configs/aloha_finetune.yaml`, `configs/g1_pretrain.yaml`, `configs/g1_midtrain.yaml`, `configs/g1_finetune.yaml`):

```bash
hale-wam-train --config configs/aloha_pretrain.yaml
hale-wam-train --config configs/g1_finetune.yaml
```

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

## Stream per robot: pretrain / midtrain / finetune

The monolithic repo is for browsing and restoring. For training there is one small streaming repo
per robot, written as Parquet with the JPEG frame, state, action and task in the same row, so a
loader gets a full multimodal sample without fetching an mp4:

| repo | robot | files | size |
|---|---|---|---|
| `naveenkumarbasaanitha/hale-wam-aloha` | ALOHA bimanual | 12 parquet + card | 0.18 GB |
| `naveenkumarbasaanitha/hale-wam-g1` | Unitree G1 | 9 parquet + card | 0.08 GB |

Episodes are partitioned deterministically 60 / 25 / 15 % into `pretrain`, `midtrain` and
`finetune` (small robots get at least one episode per split). The files are named
`data/{stage}-{shard}.parquet`; because `datasets` only recognises names like `train-00000`, name
the shards explicitly when loading:

```python
from datasets import load_dataset

ds = load_dataset(
    "naveenkumarbasaanitha/hale-wam-aloha",
    data_files={"pretrain": "data/pretrain-*.parquet"},
    split="pretrain",
    streaming=True,
)
row = next(iter(ds))                      # episode_index, frame_index, task, observation_state,
                                          # action, image_jpeg (224 px JPEG bytes)
```

Measured cold (no dataset cache, this machine): `load_dataset` 12.6 s, first row 16.8 s, then the
shards stream sequentially. The cold time is Hub resolution + the first shard; warm loads are
much faster. In the repository itself:

```python
from Halo_VLA.dataloader.hf_streaming import build_hf_streaming_dataloader

loader = build_hf_streaming_dataloader(robot="aloha", stage="pretrain", batch_size=2,
                                       img_size=224, action_dim=14, state_dim=14)
batch = next(iter(loader))                # images (B, 3, 3, 224, 224), actions (B, 16, 14), ...
```

`StreamingRobotDataset` assembles `(images, future_frames, actions, states, tokenized prompt)`
windows that match `eo_collate_fn`, so it drops into the existing trainers. It shards by
`(rank, worker)` so DDP and `num_workers > 0` do not overlap, and decodes JPEG in memory.

Rebuild and republish with `examples/publish_robot_datasets.py` (it downloads the source folder
from `hale-wam-data` and writes `data/` + a dataset card):

```bash
python examples/publish_robot_datasets.py                 # build under /tmp/hale_wam_streaming
python examples/publish_robot_datasets.py --robots aloha --push
```

### Limits

* The DROID streaming repo is described in the script but not published: `droid_one_episode` has
  100 episodes of a single real robot and was left in the monolithic repo.
* The 60/25/15 split is by episode, not by task or scene, so a rare task can land mostly in one
  split. The split is fixed (seedless) for reproducibility.
* Frames are stored as 224 px JPEG (quality 90): cheap to stream, not lossless. The source mp4s
  stay in the monolithic repo when pixel-exact data is needed.

## Limits

* The six folders are copies of local runs, not a curated benchmark: the task mix, seeds and
  episode lengths are whatever the scripted expert happened to produce.
* `droid_one_episode` is a 100-episode slice of DROID (CC BY 4.0) and keeps that licence; the
  simulation folders are MIT. See the card for the split.
* There is no train/validation split beyond `meta/info.json`'s `splits` field, and no evaluation
  episodes: `docs/behaviour_cloning.md` describes how evaluation scenes are generated.
