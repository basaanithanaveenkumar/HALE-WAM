"""``hale-wam-infer``: chat with a checkpoint, or evaluate it on a dataset."""

from __future__ import annotations

import argparse

from Navik_VLA.core.device import get_device
from Navik_VLA.evaluation.dataset_evaluation import evaluate_dataset
from Navik_VLA.evaluation.interactive import interactive


# CLI
def parse_args():
    p = argparse.ArgumentParser(description="Navik-VLA Inference")

    p.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint")
    p.add_argument("--mode", choices=["interactive", "dataset"], default="interactive")

    # Interactive-mode options
    p.add_argument("--image", nargs="*", default=[], help="Path(s) to input image(s)")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--top_p", type=float, default=1.0)

    # Dataset-mode options
    p.add_argument("--subset", default="interleave-temporal")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=2)

    # Shared
    p.add_argument("--max_seq_len", type=int, default=512)
    p.add_argument("--device", default="auto", type=get_device, help="auto | cpu | cuda | rocm (AMD) | mps (Apple); falls back if unavailable")
    p.add_argument("--log_every", type=int, default=10)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "interactive":
        interactive(args)
    else:
        evaluate_dataset(args)


if __name__ == "__main__":
    main()
