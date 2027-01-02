"""``--webdataset*`` command-line flags of ``scripts/train.py``: any dataset -> WebDataset shards."""

from __future__ import annotations

import argparse
import hashlib
import json
from typing import Any

from torch.utils.data import DataLoader

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.training.teacher_target_annotator import TeacherTargetAnnotator

#: CLI arguments that change the samples a dataset produces (they form the shard fingerprint).
DATA_ARGUMENTS = (
    "dataset", "subset", "moma_data_root", "droid_data_root", "moma_camera", "droid_camera",
    "moma_num_frames", "moma_frame_stride", "moma_max_action_len", "max_seq_len", "action_dim",
    "state_dim", "action_chunk_size", "num_predict_frames", "max_samples",
    # the LLM backbone's tokenizer defines the token ids stored in the shards
    "llm_backbone", "llm_model_id", "llm_checkpoint",
    # the validation split removes samples from the training shards
    "val_fraction", "val_seed", "hf_repo_id",
)


class WebDatasetCliOptions:
    """Adds the WebDataset flags and swaps a DataLoader's dataset for its shard stream.

    With ``--webdataset`` the first run writes the dataset (whatever ``--dataset`` built: EO,
    DROID, AIRoA MoMa) to tar shards under ``--webdataset_root``; later runs - and every
    distributed rank - stream the shards instead of decoding videos / parquet again.
    """

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        group = parser.add_argument_group("WebDataset (optional, needs hale-blocks[webdataset])")
        group.add_argument("--webdataset", action="store_true",
                           help="Convert the training dataset to WebDataset shards and stream them")
        group.add_argument("--webdataset_root", default="data/webdataset", help="Shard root directory")
        group.add_argument("--webdataset_samples_per_shard", type=int, default=256,
                           help="Samples per tar shard (keep >= ranks x DataLoader workers shards)")
        group.add_argument("--webdataset_convert_workers", type=int, default=0,
                           help="DataLoader workers reading the source dataset while converting")
        group.add_argument("--webdataset_shuffle_buffer", type=int, default=16,
                           help="In-memory sample shuffle buffer per worker while training")
        group.add_argument("--webdataset_prefetch_factor", type=int, default=2,
                           help="Batches prefetched per DataLoader worker when num_workers > 0")
        group.add_argument("--webdataset_overwrite", action="store_true", help="Re-convert existing shards")
        group.add_argument("--webdataset_hf_cache", default=True, action=argparse.BooleanOptionalAction,
                           help="Check/push WebDataset shards to Hugging Face public dataset cache")
        group.add_argument("--webdataset_hf_repo", default="naveenkumarbasaanitha/hale-wam-wds-cache",
                           help="Public Hugging Face dataset repo for WebDataset shard caching")

    @staticmethod
    def build_config(args: argparse.Namespace) -> Any:
        """The ``hale_core`` ``WebDatasetConfig`` for ``args`` (imports HaleBlocks lazily)."""
        try:
            from hale_core.config.sections.webdataset import WebDatasetConfig
        except ImportError as exc:  # pragma: no cover - depends on the environment
            from hale_core.exceptions import MissingDependencyError

            raise MissingDependencyError(
                "hale_core.config.sections.webdataset",
                "--webdataset needs HaleBlocks: pip install -e '.[webdataset]'",
            ) from exc
        return WebDatasetConfig(
            enabled=args.webdataset,
            root=args.webdataset_root,
            samples_per_shard=args.webdataset_samples_per_shard,
            convert_workers=args.webdataset_convert_workers,
            shuffle_buffer=args.webdataset_shuffle_buffer,
            overwrite=args.webdataset_overwrite,
        )

    @staticmethod
    def fingerprint(
        args: argparse.Namespace,
        *,
        config: Any | None = None,
        split: str = "train",
    ) -> str:
        """Hash of the arguments and teacher target specs that change the dataset's samples."""
        # Hash every argument that changes the samples, so stale shards are not reused.
        spec = {name: getattr(args, name, None) for name in DATA_ARGUMENTS}
        if split != "train":
            spec["split"] = split  # separate train and validation shard directories
        # Image size can come from the YAML / --model_option instead of a flag (only added when
        # set, so shards written before these options existed keep their fingerprint).
        from Navik_VLA.core.config.overrides import parse_model_options

        overrides = {**(getattr(args, "model_overrides", None) or {}),
                     **parse_model_options(getattr(args, "model_option", None))}
        if overrides.get("img_size") is not None:
            spec["img_size"] = overrides["img_size"]
        for name in ("prediction_horizon_seconds", "history_horizon_seconds", "stride_horizon_seconds"):
            value = getattr(args, name, None)
            if value is not None:
                spec[name] = value
        # Only add token multiplicity when > 1 so legacy 1/1 shard fingerprints stay unchanged.
        for name in ("num_world_tokens_per_frame", "num_action_query_tokens"):
            candidates = [
                getattr(args, name, None),
                overrides.get(name),
                getattr(config, name, None) if config is not None else None,
            ]
            resolved = [int(v) for v in candidates if v is not None]
            if resolved and max(resolved) > 1:
                spec[name] = max(resolved)
        teacher_spec = TeacherTargetAnnotator.teacher_fingerprint_spec(config)  # include embedded teacher settings
        if teacher_spec is not None:
            spec["teacher_targets"] = teacher_spec
        return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()

    @classmethod
    def prepare_loader(
        cls,
        loader: DataLoader,
        args: argparse.Namespace,
        *,
        config: Any | None = None,
        device: Any | None = None,
        split: str = "train",
    ) -> DataLoader:
        """``loader`` unchanged without ``--webdataset``; otherwise the same loader (batch size,
        collate function, workers) over the dataset's WebDataset stream with embedded teacher targets."""
        needs_teachers = TeacherTargetAnnotator.needs_teachers(config)
        if not args.webdataset:
            if needs_teachers:
                raise NavikVLAConfigError(
                    "teacher targets require data.webdataset.enabled: true "
                    "(WebDataset is the only cache for DINO/DA3 targets)"
                )
            return loader
        from hale_core.data.webdataset import WebDatasetAdapter

        # 1. Check Hugging Face public dataset cache before converting locally, and push new shards back.
        fingerprint = cls.fingerprint(args, config=config, split=split)
        subpath = f"{args.dataset}-{split}-{fingerprint[:12]}"
        hf_repo = getattr(args, "webdataset_hf_repo", None)
        use_hf_cache = bool(getattr(args, "webdataset_hf_cache", False) and hf_repo)
        cache = None
        if use_hf_cache and not getattr(args, "webdataset_overwrite", False):
            from Navik_VLA.hub.hf_webdataset_cache import HFWebDatasetCache

            cache = HFWebDatasetCache(hf_repo)
            cache.restore_if_present(args.webdataset_root, subpath)

        # 2. Wrap source dataset with TeacherTargetAnnotator so teachers run only on shard conversion.
        source_dataset = (
            TeacherTargetAnnotator.from_config(loader.dataset, config, device=device or "cpu")
            if needs_teachers
            else loader.dataset
        )
        workers = max(loader.num_workers, int(getattr(args, "num_workers", 0) or 0))
        stream = WebDatasetAdapter(cls.build_config(args)).prepare(
            source_dataset,
            subpath,
            training=(split == "train"),
            loader_workers=workers,
            fingerprint=fingerprint,
        )
        if use_hf_cache:
            if cache is None:
                from Navik_VLA.hub.hf_webdataset_cache import HFWebDatasetCache

                cache = HFWebDatasetCache(hf_repo)
            cache.push_if_absent(args.webdataset_root, subpath)
        # 3. Wrap the local WebDataset stream with multi-worker disk prefetching.
        import torch

        loader_kwargs: dict = {
            "batch_size": loader.batch_size,
            "num_workers": workers,
            "collate_fn": loader.collate_fn,
            "pin_memory": loader.pin_memory or torch.cuda.is_available(),
            "drop_last": loader.drop_last,
        }
        if workers > 0:
            pf = int(getattr(args, "webdataset_prefetch_factor", 2) or 2)
            loader_kwargs["prefetch_factor"] = max(1, pf)
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["multiprocessing_context"] = "spawn"
        return DataLoader(stream, **loader_kwargs)
