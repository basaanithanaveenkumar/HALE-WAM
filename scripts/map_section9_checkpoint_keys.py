"""CLI wrapper to map checkpoints between legacy and Section 9.3 sequential keys."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from loguru import logger

from Navik_VLA.core.nodes.checkpoint_key_mapper import CheckpointKeyMapper


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Map checkpoint keys between legacy and Section 9.3 sequential formats."
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=CheckpointKeyMapper.SUPPORTED_MODELS,
        help="Model kind whose checkpoint keys should be translated.",
    )
    parser.add_argument("--src", required=True, help="Path to source checkpoint file.")
    parser.add_argument("--dst", required=True, help="Path to destination checkpoint file.")
    parser.add_argument(
        "--inverse",
        action="store_true",
        help="Map sequential keys back to legacy keys.",
    )
    return parser


def _unmap_checkpoint_file(model_kind: str, src_path: Path, dst_path: Path) -> Path:
    ckpt: Any = torch.load(src_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        updated = dict(ckpt)
        updated["model_state_dict"] = CheckpointKeyMapper.unmap_state_dict(
            model_kind, ckpt["model_state_dict"]
        )
        payload: Any = updated
    else:
        payload = CheckpointKeyMapper.unmap_state_dict(model_kind, ckpt)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, dst_path)
    logger.info("Unmapped '{}' checkpoint keys: {} -> {}", model_kind, src_path, dst_path)
    return dst_path


def main(argv: list[str] | None = None) -> int:
    """Parse ``--model``, ``--src``, ``--dst``, and optional ``--inverse`` and convert checkpoint.

    Args:
        argv: Optional argument list; defaults to ``sys.argv[1:]`` when ``None``.

    Returns:
        Process exit code (``0`` on success).
    """
    args = _build_parser().parse_args(argv)
    if args.inverse:
        _unmap_checkpoint_file(args.model, Path(args.src), Path(args.dst))
    else:
        CheckpointKeyMapper.map_checkpoint_file(args.model, args.src, args.dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
