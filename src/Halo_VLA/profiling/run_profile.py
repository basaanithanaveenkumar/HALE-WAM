"""Profile one stand-in component: latency, FLOPs and optionally a torch profiler trace."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from hale_core.profiling import ModelProfiler
from loguru import logger

from Halo_VLA.profiling.profile_component_builder import ProfileComponentBuilder


def run_profile(args: argparse.Namespace) -> None:
    device = torch.device(args.device)

    # The profile report is this command's output (stdout); progress and file paths go to loguru.
    print(f"\n[profile] HALE-WAM  component={args.component}  device={device}  "
          f"batch={args.batch_size}  emb_dim={args.emb_dim}  n_layers={args.n_layers}")

    builder = ProfileComponentBuilder(batch_size=args.batch_size, emb_dim=args.emb_dim,
                                      n_layers=args.n_layers, n_heads=args.n_heads, mlp_dim=args.mlp_dim)
    model, dummy = builder.build(args.component)
    model = model.to(device).eval()

    if isinstance(dummy, tuple):
        dummy = tuple(t.to(device) for t in dummy)
    else:
        dummy = dummy.to(device)

    def _forward():
        return model(*dummy) if isinstance(dummy, tuple) else model(dummy)

    with torch.no_grad():
        for _ in range(args.warmup):
            _forward()

    profiler = ModelProfiler(
        model,
        use_cuda_events=(device.type == "cuda"),
        use_torch_profiler=args.torch_profiler,
        torch_profiler_trace=args.trace,
    )

    with torch.no_grad(), profiler.profile():
        _forward()

    report = profiler.report()
    print("\n" + report.summary_table(top_k=args.top, sort_by=args.sort))

    if args.torch_profiler:
        print("\n-- torch.profiler key averages --")
        print(report.torch_key_averages())

    if args.json:
        import json
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(report.to_dict(), f, indent=2)
        logger.info("profile JSON written to {}", args.json)

    if args.trace:
        logger.info("Chrome trace written to {}", args.trace)
