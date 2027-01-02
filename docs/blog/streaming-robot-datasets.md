# Per-robot streaming datasets on Hugging Face

## Why

Local `outputs/data` folders required gigabytes of disk space and mixed robots with different joint counts. Standard LeRobot MP4s also could not stream row-by-row through `datasets.load_dataset(..., streaming=True)`.

## What

`RobotStreamingBuilder` (`src/Navik_VLA/data_gen/streaming_builder.py`) and `StreamingRobotDataset` (`src/Navik_VLA/dataloader/hf_streaming/`) publish and stream three separate public Hugging Face datasets with embedded JPEG frames and `pretrain` / `midtrain` / `finetune` splits:

- `naveenkumarbasaanitha/hale-wam-aloha` (14-DoF ALOHA)
- `naveenkumarbasaanitha/hale-wam-g1` (29-DoF Unitree G1)
- `naveenkumarbasaanitha/hale-wam-droid` (7-DoF DROID)

Training configs (`configs/robots/aloha_{pretrain,midtrain,finetune}.yaml`, `configs/robots/g1_{pretrain,midtrain,finetune}.yaml`, `configs/robots/aloha_bimanual_bc.yaml`, `configs/robots/g1_humanoid_bc.yaml`) all stream via `--dataset hf_stream`.
