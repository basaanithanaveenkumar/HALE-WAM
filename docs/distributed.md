# Distributed training: DDP and WebDataset

DistributedDataParallel is the default. The runtime lives in `src/Navik_VLA/training/`.

```mermaid
flowchart LR
  CLI["hale-wam-train"] --> L{"DDPLauncher"}
  L -->|"several CUDA GPUs, or --nproc"| W["one spawned process per GPU"]
  L -->|"one GPU / CPU / MPS, or under torchrun"| P["this process"]
  W --> T["train_lean(args)"]
  P --> T
  T --> S["DDPSession: process group, device, data shard"]
```

## Running it

```bash
hale-wam-train --config configs/base.yaml                 # every visible CUDA GPU
hale-wam-train --config configs/base.yaml --nproc 2       # two processes
CUDA_VISIBLE_DEVICES=0 hale-wam-train --config configs/base.yaml   # one GPU, no DDP
torchrun --nproc_per_node 4 -m Navik_VLA.cli.train --config configs/base.yaml   # torchrun / multi-node
hale-wam-train --config configs/smoke/overfit.yaml --device cpu --nproc 2   # DDP over Gloo, for testing
```

`--batch_size` is per process; the effective batch is `batch_size x grad_accum_steps x processes`.
If `torchrun` hangs on a laptop whose hostname does not resolve, add `--master_addr 127.0.0.1`.

## The pieces

| piece | file | what it does |
|---|---|---|
| `train_lean` | `training/lean_trainer.py` | the whole run, readable top to bottom |
| `DDPLauncher` | `training/ddp_launcher.py` | decides the number of processes and starts them |
| `DDPSession` | `training/ddp_session.py` | process group (NCCL on CUDA, Gloo on CPU), `DistributedSampler` shard, epoch averages |
| `NavikVLATrainingStep` | `training/training_step/` | model forward and all losses in one `forward`, so DDP sees every parameter |
| `CheckpointManager` | `training/checkpoint_manager.py` | save, prune, resume |
| `WebDatasetCliOptions` | `training/webdataset_cli.py` | `--webdataset*` flags to HaleBlocks' shard stream |

Only rank 0 logs, writes TensorBoard and GIFs, validates and saves. Checkpoints hold the unwrapped
state dict, so they load the same way with or without DDP. Gradients are synchronised once per
weight update, not on every accumulation micro-batch.

## WebDataset

```bash
uv pip install -e '.[webdataset]'
hale-wam-train --config configs/examples/webdataset.yaml
```

| flag | default | meaning |
|---|---|---|
| `--webdataset` | off | convert the training set to shards once and stream them |
| `--webdataset_root` | `data/webdataset` | shard folder |
| `--webdataset_samples_per_shard` | 256 | samples per tar file |
| `--webdataset_convert_workers` | 0 | loader workers while converting |
| `--webdataset_shuffle_buffer` | 1000 | in-memory shuffle while training |
| `--webdataset_overwrite` | off | convert again even if shards exist |
