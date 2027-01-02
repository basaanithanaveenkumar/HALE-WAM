"""Profile one stand-in component: latency, FLOPs and optionally a torch profiler trace."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from hale_core.profiling import ModelProfiler
from loguru import logger

from Navik_VLA.metrics.performance.inference_vla_wrapper import InferenceNavikVLMWrapper
from Navik_VLA.metrics.performance.profile_component_builder import ProfileComponentBuilder
from Navik_VLA.metrics.diagnostics.param_count import log_module_parameters


def _build_from_config(args: argparse.Namespace, device: torch.device):
    """Build real NavikVLM inference wrapper from YAML config, excluding training losses."""
    from Navik_VLA.training.model_factory import ModelFactory
    from Navik_VLA.training.train_arg_parser import parse_args as parse_train_args

    old_argv = sys.argv
    sys.argv = ["train", "--config", args.config]
    try:
        train_args = parse_train_args()
    finally:
        sys.argv = old_argv

    factory = ModelFactory(train_args)
    cfg = factory.config()
    cfg.depth_action_consistency_enabled = False
    model, _ = factory.build(cfg, device)
    model.eval()
    wrapper = InferenceNavikVLMWrapper(
        model, include_world_model=bool(getattr(args, "include_world_model", False))
    )
    img_t = getattr(train_args, "moma_num_frames", 3)
    ids = torch.tensor(
        [[cfg.image_token_id] * img_t + [cfg.state_token_id, cfg.action_token_id]]
        * args.batch_size
    )
    dummy = (
        torch.randn(args.batch_size, img_t, 3, cfg.img_size, cfg.img_size),
        ids,
        torch.ones_like(ids),
        torch.randn(args.batch_size, 1, cfg.state_dim),
    )
    return wrapper, dummy


def run_profile(args: argparse.Namespace) -> None:
    device = torch.device(args.device)

    logger.info(
        "[profile] HALE-WAM  component={}  config={}  inference_only={}  device={}  batch={}",
        args.component,
        args.config or "stub",
        getattr(args, "inference_only", False),
        device,
        args.batch_size,
    )

    if getattr(args, "config", None):
        model, dummy = _build_from_config(args, device)
    else:
        builder = ProfileComponentBuilder(
            batch_size=args.batch_size,
            emb_dim=args.emb_dim,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            mlp_dim=args.mlp_dim,
        )
        model, dummy = builder.build(args.component)
    model = model.to(device).eval()
    log_module_parameters(model, model_name="ProfileTarget", logger_fn=logger)

    if isinstance(dummy, tuple):
        dummy = tuple(t.to(device) for t in dummy)
    else:
        dummy = dummy.to(device)

    def _forward():
        return model(*dummy) if isinstance(dummy, tuple) else model(dummy)

    with torch.no_grad():
        for _ in range(args.warmup):
            _forward()
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _forward()
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        e2e_ms = (time.perf_counter() - t0) * 1000.0
    logger.info("[latency] Inference-only end-to-end forward: {:.2f} ms (batch={})", e2e_ms, args.batch_size)

    profiler = ModelProfiler(
        model,
        use_cuda_events=(device.type == "cuda"),
        use_torch_profiler=args.torch_profiler,
        torch_profiler_trace=args.trace,
    )

    with torch.no_grad(), profiler.profile():
        _forward()

    report = profiler.report()
    logger.info("\n{}", report.summary_table(top_k=args.top, sort_by=args.sort))

    if args.torch_profiler:
        logger.info("-- torch.profiler key averages --\n{}", report.torch_key_averages())

    if args.json:
        import json
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(report.to_dict(), f, indent=2)
        logger.info("profile JSON written to {}", args.json)

    if args.trace:
        logger.info("Chrome trace written to {}", args.trace)
