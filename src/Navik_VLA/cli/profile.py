"""``hale-wam-profile``: latency and FLOPs of the model's components."""

from __future__ import annotations

import argparse

from Navik_VLA.core.device import get_device
from Navik_VLA.metrics.performance.profile_component_builder import PROFILE_COMPONENTS
from Navik_VLA.cli.run_profile import run_profile


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HALE-WAM profiler")
    p.add_argument("--component",     default="vla", choices=list(PROFILE_COMPONENTS))
    p.add_argument("--config",        default=None, metavar="YAML",
                   help="Optional run YAML (e.g. configs/nimbus/pretrain.yaml) for real NavikVLM profiling")
    p.add_argument("--inference-only", action="store_true",
                   help="Exclude training-only modules (depth consistency, VGG/SSIM) when profiling --config")
    p.add_argument("--include-world-model", action="store_true",
                   help="Include MeanFlow DiT sampling during --inference-only profiling")
    p.add_argument("--device",        default="auto", type=get_device)
    p.add_argument("--batch-size",    type=int, default=2)
    p.add_argument("--emb-dim",       type=int, default=256,  help="use 1024 for full-scale")
    p.add_argument("--n-heads",       type=int, default=4,    help="use 8 for full-scale")
    p.add_argument("--n-layers",      type=int, default=3,    help="use 6 for full-scale")
    p.add_argument("--mlp-dim",       type=int, default=512,  help="use 2048 for full-scale")
    p.add_argument("--top",           type=int, default=40)
    p.add_argument("--sort",          default="latency", choices=["latency", "flops", "matmuls"])
    p.add_argument("--warmup",        type=int, default=1)
    p.add_argument("--torch-profiler", action="store_true")
    p.add_argument("--trace",         default=None)
    p.add_argument("--json",          default=None)
    return p.parse_args()


def main() -> None:
    run_profile(parse_args())


if __name__ == "__main__":
    main()
