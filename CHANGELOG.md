# Changelog

## [Unreleased] - repository restructure

### Changed
- `config/`, `dataloader/` and `utils/` moved into `src/Halo_VLA/`; imports are `Halo_VLA.*` (no `src/Halo_VLA` on `PYTHONPATH`).
- Building blocks moved to `Halo_VLA.nn`; `models/` keeps the assembled models.
- Tests split into `tests/unit/` and `tests/integration/`.

### Added
- `HaloVLMConfig.moe_router` and the `ROUTERS` registry; `CheckpointLoader` for old and new checkpoints; project `CLAUDE.md`.

### Fixed
- Standalone `HeadAttn` scaled by the model width instead of the head width.
- Training tests patched a loader `train.py` no longer calls.
- HaleBlocks pinned to the branch that provides `hale_core.exceptions`; `decord` limited to Linux.

## Unreleased

- Added Q-Former and gated cross-attention image projectors, selected with `HaloVLMConfig.proj_type` (`mlp` | `qformer` | `gated_cross_attention`), plus `--projector_type` / `--num_query_tokens` in `scripts/train.py`
