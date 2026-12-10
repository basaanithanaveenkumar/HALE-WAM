"""Training dataloaders selectable by ``--dataset`` (EO-Data1.5M, DROID, AIRoA MoMa, language)."""

from __future__ import annotations

import argparse
from typing import Any

from Halo_VLA.exceptions import HaloVLAConfigError
from hale_core.registry import NamedRegistry
from torch.utils.data import DataLoader

from Halo_VLA.dataloader.airoa_moma_dataset import build_airoa_moma_dataloader
from Halo_VLA.dataloader.droid_dataset import build_droid_dataloader
from Halo_VLA.dataloader.eo_dataset import build_eo_dataloader
from Halo_VLA.dataloader.language_dataset import build_language_dataloader

#: ``--dataset`` -> builder ``(args, img_size, tokenizer) -> DataLoader``.
TRAIN_DATALOADERS = NamedRegistry("training dataset")


@TRAIN_DATALOADERS.register_module(name="eo")
def _build_eo_loader(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
    """EO-Data1.5M from the Hugging Face Hub (``--subset``)."""
    return build_eo_dataloader(
        subset=args.subset,
        split="train",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        img_size=img_size,
        max_seq_len=args.max_seq_len,
        action_dim=args.action_dim,
        state_dim=args.state_dim,
        num_predict_frames=args.num_predict_frames,
        shuffle=True,
        max_samples=args.max_samples,
        tokenizer=tokenizer,
    )


@TRAIN_DATALOADERS.register_module(name="droid")
def _build_droid_loader(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
    """DROID in LeRobot format from ``--droid_data_root``."""
    if not args.droid_data_root:
        raise HaloVLAConfigError("--droid_data_root is required when --dataset droid")
    return build_droid_dataloader(
        data_root=args.droid_data_root,
        batch_size=args.batch_size,
        num_workers=args.moma_num_workers,
        img_size=img_size,
        max_seq_len=args.max_seq_len,
        max_action_len=args.moma_max_action_len,
        action_dim=args.action_dim,
        state_dim=args.state_dim,
        camera=args.droid_camera,
        normalize=args.droid_normalize,
        frame_cache_dir=args.droid_frame_cache_dir,
        all_moments=args.droid_all_moments,
        num_sample_frames=args.moma_num_frames,
        num_predict_frames=args.num_predict_frames,
        frame_stride=args.moma_frame_stride,
        action_horizon=args.action_chunk_size,
        action_tokens=args.action_decoding != "flow",
        action_token_bins=args.action_token_bins,
        action_token_steps=args.action_token_steps or args.action_chunk_size,
        shuffle=True,
        max_samples=args.max_samples,
        tokenizer=tokenizer,
    )


@TRAIN_DATALOADERS.register_module(name="moma")
def _build_moma_loader(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
    """AIRoA MoMa from a local clone at ``--moma_data_root``."""
    if not args.moma_data_root:
        raise HaloVLAConfigError("--moma_data_root is required when --dataset moma")
    moma_workers = args.moma_num_workers
    return build_airoa_moma_dataloader(
        data_root=args.moma_data_root,
        batch_size=args.batch_size,
        num_workers=moma_workers,
        img_size=img_size,
        max_seq_len=args.max_seq_len,
        max_action_len=args.moma_max_action_len,
        action_dim=args.action_dim,
        state_dim=args.state_dim,
        num_sample_frames=args.moma_num_frames,
        num_predict_frames=args.num_predict_frames,
        frame_stride=args.moma_frame_stride,
        camera=args.moma_camera,
        shuffle=True,
        max_samples=args.max_samples,
        tokenizer=tokenizer,
    )


@TRAIN_DATALOADERS.register_module(name="language")
def _build_language_loader(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
    """A text dataset (TinyStories by default): the model reads text and dreams the next chunks."""
    return build_language_dataloader(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        tokenizer=tokenizer,
        dataset_name=args.language_dataset,
        text_column=args.language_text_column,
        split=args.language_split,
        streaming=args.language_streaming,
        img_size=img_size,
        max_seq_len=args.max_seq_len,
        words_per_frame=args.language_words_per_frame,
        num_context_chunks=args.language_context_chunks,
        num_predict_frames=args.num_predict_frames,
        max_samples=args.max_samples,
        shuffle=True,
    )


def build_train_dataloader(args: argparse.Namespace, img_size: int, tokenizer: Any = None) -> DataLoader:
    """The training loader for ``args.dataset``.

    Args:
        args: parsed ``scripts/train.py`` arguments.
        img_size: model input resolution.
        tokenizer: the pretrained LLM's tokenizer, or ``None`` for the datasets' default.

    Raises:
        HaloVLAConfigError: for an unregistered dataset or a missing data root.
    """
    if args.dataset not in TRAIN_DATALOADERS:
        raise HaloVLAConfigError(f"unknown --dataset {args.dataset!r}; choose one of {list(TRAIN_DATALOADERS)}")
    if getattr(args, "action_decoding", "flow") != "flow" and args.dataset != "droid":
        raise HaloVLAConfigError(
            f"--action_decoding {args.action_decoding} needs LeRobot data (--dataset droid) with "
            "ground-truth tokens from hale-wam-action-tokens")
    return TRAIN_DATALOADERS.get(args.dataset)(args, img_size, tokenizer)
