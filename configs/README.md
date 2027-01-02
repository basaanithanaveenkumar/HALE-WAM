# HALE-WAM Config Map

All configuration under `configs/` follows the **Section 9.1** 12-directory modular layout. Each directory holds focused YAML node specs composed together by top-level recipes in `configs/recipes/`.

```text
configs/
├── layers/          # Primitive layer specs (attention.yaml, injection.yaml)
├── blocks/          # Reusable block specs (decoder_blocks.yaml)
├── models/          # Sequential model graphs (decoder_transformer.yaml, decoder_transformer_looped.yaml, dit.yaml, navik_vlm.yaml, ouro_looped.yaml, rgb_frame_predictor.yaml, vis_transformer.yaml)
├── losses/          # Loss definitions (decoder_mse.yaml, dit_velocity_mse.yaml, navik_vlm_multitask.yaml, vis_transformer_mse.yaml)
├── metrics/         # Metric sets (decoder_metrics.yaml, world_model_metrics.yaml)
├── data/            # Dataset specs & license policy (decoder_synthetic.yaml, license_policy.yaml)
├── processing/      # Preprocessing / transform specs (identity.yaml)
├── training/        # Training loop hyperparameters (decoder_pretrain.yaml)
├── visualization/   # Visualization specs (decoder_viz.yaml)
├── logging/         # Logging configuration (default.yaml)
├── pipelines/       # Execution stage graphs (decoder_prototype.yaml)
└── recipes/         # End-to-end runnable recipes (decoder_transformer_prototype.yaml, decoder_transformer_variant.yaml, ouro_looped_prototype.yaml)
```

## Directory Roles

| Directory | Purpose | Current Files |
|---|---|---|
| `configs/layers/` | Low-level layer building blocks | `attention.yaml`, `injection.yaml` |
| `configs/blocks/` | Composed transformer/network blocks | `decoder_blocks.yaml` |
| `configs/models/` | Full Section 9.3 sequential model definitions (`stack` / `loop` / `operation_order`) | `decoder_transformer.yaml`, `decoder_transformer_looped.yaml`, `dit.yaml`, `navik_vlm.yaml`, `ouro_looped.yaml`, `rgb_frame_predictor.yaml`, `vis_transformer.yaml` |
| `configs/losses/` | Registered loss modules and weights | `decoder_mse.yaml`, `dit_velocity_mse.yaml`, `navik_vlm_multitask.yaml`, `vis_transformer_mse.yaml` |
| `configs/metrics/` | Config-selected evaluation/training metrics (`METRICS` registry) | `decoder_metrics.yaml`, `world_model_metrics.yaml` |
| `configs/data/` | Dataset definitions and strict licensing policy | `decoder_synthetic.yaml`, `license_policy.yaml` |
| `configs/processing/` | Data preprocessing transforms | `identity.yaml` |
| `configs/training/` | Optimizer, scheduler, batching, and precision settings | `decoder_pretrain.yaml` |
| `configs/visualization/` | Output visualization definitions | `decoder_viz.yaml` |
| `configs/logging/` | Console/file logging settings (`loguru`) | `default.yaml` |
| `configs/pipelines/` | Multi-stage pipeline topology | `decoder_prototype.yaml` |
| `configs/recipes/` | Complete runnable recipes referencing the directories above by name | `decoder_transformer_prototype.yaml`, `decoder_transformer_variant.yaml`, `ouro_looped_prototype.yaml` |

## Running Recipes

Recipes in `configs/recipes/` bind a `pipeline`, `logging` profile, `seed`, named `stages` (each selecting `model`, `data`, `processing`, `losses`, `metrics`, `training`, and optional `init_from`), `evaluation`, and `visualization` entries. They are loaded and validated upfront by `RecipeLoader` and executed via `PipelineRunner`:

```bash
python -m Navik_VLA.cli.run --config configs/recipes/decoder_transformer_prototype.yaml
```

Optional flags: `--resume <checkpoint_path>` and `--output-root <dir>` (defaults to `outputs/recipes`).

## Commercial Permissive License Policy

`configs/data/license_policy.yaml` enforces the repository's strict commercial permissive licensing policy for training datasets (via `LicensePolicy` / `LicenseFilter`):

- **Allowed (zero-restriction):** `cc0`, `public-domain`, `mit`, `apache-2.0`, `bsd-2-clause`, `bsd-3-clause`, `isc`, `unlicense`, `0bsd`, `zlib`, `pddl`
- **Allowed with attribution tracking (`NOTICE.md`):** `odc-by`, `cc-by-4.0`
- **Strictly denied:** `nc`, `non-commercial`, `sa`, `share-alike`, `gpl`, `agpl`, `lgpl`, `gated`, `unknown` (as well as empty or unrecognized licenses)
