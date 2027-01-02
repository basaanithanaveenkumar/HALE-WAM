"""Record and verify deterministic numerical baselines across HALE-WAM refactors.

Usage:
    uv run --no-sync python scripts/verify_refactor_baseline.py --record <path.pt>
    uv run --no-sync python scripts/verify_refactor_baseline.py --verify <path.pt>
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch


def _build_tiny_vlm() -> Any:
    """Build a small deterministic NavikVLM matching test_gradient_flow.py."""
    from Navik_VLA.core.config import NavikVLMConfig
    from Navik_VLA.nn.models.navik_vla import NavikVLM

    cfg = NavikVLMConfig(
        img_size=32,
        patch_size=8,
        emb_dim=64,
        dec_num_layers=2,
        dec_num_heads=4,
        dec_mlp_dim=128,
        vocab_size=256,
        state_token_id=10,
        action_token_id=11,
        world_video_token_id=12,
        image_token_id=13,
        state_dim=14,
        action_dim=14,
        action_chunk_size=4,
        action_decoding="flow",
        flow_prediction="data",
        flow_hidden_dim=64,
        flow_num_layers=2,
        flow_num_heads=4,
        flow_sde_enabled=False,
        enable_visual_dit=True,
        world_model_targets=("rgb", "depth"),
        dit_patch_size=4,
        dit_hidden_size=64,
        dit_depth=2,
        dit_num_heads=4,
        num_visual_predict_frames=2,
        dit_spatial_highway_channels=3,
        dit_cfg_dropout_prob=0.0,
        meanflow_warmup_steps=100,
        ego_motion_enabled=True,
    )
    return NavikVLM(cfg)


def _capture_navik_vlm(state_dict: dict[str, torch.Tensor] | None = None) -> dict[str, Any]:
    """Run NavikVLM forward, flow loss, world-model loss, and gradient norm capture."""
    torch.manual_seed(42)
    model = _build_tiny_vlm().train()
    if state_dict is not None:
        model.load_state_dict(state_dict, strict=True)
    cfg = model.config

    torch.manual_seed(42)
    images = torch.randn(1, 2, 3, 32, 32, requires_grad=True)
    states = torch.randn(1, 2, 14, requires_grad=True)
    input_ids = torch.tensor(
        [[
            cfg.image_token_id,
            cfg.image_token_id,
            cfg.state_token_id,
            cfg.state_token_id,
            cfg.world_video_token_id,
            cfg.world_video_token_id,
            cfg.action_token_id,
        ]],
        dtype=torch.long,
    )
    attention_mask = torch.ones_like(input_ids)
    target_actions = torch.randn(1, 4, 14)
    action_mask = torch.ones(1, 4)
    future_frames = torch.randn(1, 2, 3, 32, 32)
    future_geometry = torch.randn(1, 2, 4, 32, 32)
    geometry_valid = torch.ones(1, 2, 1, 32, 32)

    logits, act_h, vis_ctx, queries = model(
        images=images,
        input_ids=input_ids,
        attention_mask=attention_mask,
        states=states,
    )

    torch.manual_seed(101)
    act_loss = model.compute_flow_loss(act_h, target_actions, action_mask)
    model.zero_grad(set_to_none=True)
    act_loss.backward(retain_graph=True)
    action_grad_norms = {
        name: float(param.grad.detach().norm().item())
        for name, param in model.named_parameters()
        if param.grad is not None
    }

    vp = model.meanflow_visual_predictor
    torch.manual_seed(202)
    wm_out = vp.compute_loss(
        future_frames,
        vis_ctx,
        present_frame=images[:, -1],
        future_geometry=future_geometry,
        geometry_valid=geometry_valid,
        world_video_query_hiddens=queries,
        action_hiddens=act_h,
    )
    wm_scalars = {
        key: float(val.detach().item())
        for key, val in wm_out.items()
        if isinstance(val, torch.Tensor) and val.numel() == 1
    }

    return {
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "logits": logits.detach().cpu(),
        "act_h": act_h.detach().cpu(),
        "vis_ctx": vis_ctx.detach().cpu(),
        "queries": queries.detach().cpu(),
        "act_loss": float(act_loss.detach().item()),
        "wm_scalars": wm_scalars,
        "action_grad_norms": action_grad_norms,
    }


def _capture_metrics() -> dict[str, Any]:
    """Capture action and geometry metric outputs on fixed tensors."""
    from Navik_VLA.metrics.quality.action_chunk_accuracy_metric import ActionChunkAccuracyMetric
    from Navik_VLA.metrics.quality.action_l1_metric import ActionL1Metric
    from Navik_VLA.metrics.quality.action_mse_metric import ActionMSEMetric
    from Navik_VLA.metrics.quality.trajectory_smoothness_metric import TrajectorySmoothnessMetric
    from Navik_VLA.metrics.quality.boundary_f1 import BoundaryF1
    from Navik_VLA.metrics.quality.geometry_errors import GeometryErrors

    torch.manual_seed(42)
    pred_actions = torch.randn(2, 8, 14)
    target_actions = torch.randn(2, 8, 14)
    mask = torch.ones(2, 8)
    action_metrics: dict[str, float] = {}
    for prefix, metric, args in (
        ("l1", ActionL1Metric(action_dim=14), (pred_actions, target_actions, mask)),
        ("mse", ActionMSEMetric(action_dim=14), (pred_actions, target_actions, mask)),
        ("chunk_acc", ActionChunkAccuracyMetric(), (pred_actions, target_actions)),
        ("smoothness", TrajectorySmoothnessMetric(), (pred_actions, target_actions)),
    ):
        metric.update(*args)
        for key, val in metric.compute().items():
            action_metrics[f"{prefix}.{key}"] = float(val)

    pred_depth = (torch.rand(16, 16) + 0.5).numpy()
    true_depth = (torch.rand(16, 16) + 0.5).numpy()
    valid = torch.ones(16, 16, dtype=torch.bool).numpy()
    geom_metrics = {
        "boundary_f1_depth": float(BoundaryF1.depth(pred_depth, true_depth, valid)),
        "depth_abs_rel": float(GeometryErrors.depth_abs_rel(pred_depth, true_depth, valid)),
    }
    return {"action": action_metrics, "geometry": geom_metrics}


def _capture_rl_advantage() -> dict[str, Any]:
    """Capture AdvantageEstimator outputs on fixed rollout arrays."""
    from Navik_VLA.rl.algorithms.advantage_estimator import AdvantageEstimator

    torch.manual_seed(42)
    reward = torch.randn(16).numpy()
    value = torch.randn(17).numpy()
    estimator = AdvantageEstimator(gamma=0.99, lam=0.95)
    advantages, returns = estimator.estimate(reward, value, terminated=True)
    return {
        "advantages": torch.from_numpy(advantages),
        "returns": torch.from_numpy(returns),
    }


def _record(out_path: Path) -> None:
    """Record full baseline snapshot to disk."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "navik_vlm": _capture_navik_vlm(),
        "metrics": _capture_metrics(),
        "rl_advantage": _capture_rl_advantage(),
    }
    torch.save(payload, out_path)
    print(f"Recorded refactor baseline to {out_path}")


def _max_abs_diff(a: Any, b: Any) -> float:
    """Compute max absolute difference between nested tensors/floats/dicts."""
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return float((a.float() - b.float()).abs().max().item())
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            raise AssertionError(f"Key mismatch: {set(a.keys()) ^ set(b.keys())}")
        return max((_max_abs_diff(a[k], b[k]) for k in a), default=0.0)
    raise TypeError(f"Unsupported types for diff: {type(a)} vs {type(b)}")


def _verify(ref_path: Path, tol: float) -> None:
    """Verify current code matches the recorded baseline within tolerance."""
    ref = torch.load(ref_path, map_location="cpu", weights_only=False)
    cur_vlm = _capture_navik_vlm(state_dict=ref["navik_vlm"]["state_dict"])
    cur_metrics = _capture_metrics()
    cur_rl = _capture_rl_advantage()

    checks = {
        "navik_vlm.logits": _max_abs_diff(ref["navik_vlm"]["logits"], cur_vlm["logits"]),
        "navik_vlm.act_h": _max_abs_diff(ref["navik_vlm"]["act_h"], cur_vlm["act_h"]),
        "navik_vlm.vis_ctx": _max_abs_diff(ref["navik_vlm"]["vis_ctx"], cur_vlm["vis_ctx"]),
        "navik_vlm.queries": _max_abs_diff(ref["navik_vlm"]["queries"], cur_vlm["queries"]),
        "navik_vlm.act_loss": _max_abs_diff(ref["navik_vlm"]["act_loss"], cur_vlm["act_loss"]),
        "navik_vlm.wm_scalars": _max_abs_diff(ref["navik_vlm"]["wm_scalars"], cur_vlm["wm_scalars"]),
        "navik_vlm.action_grad_norms": _max_abs_diff(
            ref["navik_vlm"]["action_grad_norms"], cur_vlm["action_grad_norms"]
        ),
        "metrics": _max_abs_diff(ref["metrics"], cur_metrics),
        "rl_advantage": _max_abs_diff(ref["rl_advantage"], cur_rl),
    }

    failed = False
    for name, diff in checks.items():
        status = "PASS" if diff <= tol else "FAIL"
        if diff > tol:
            failed = True
        print(f"[{status}] {name}: max_abs_diff={diff:.3e} (tol={tol:.3e})")
    if failed:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", type=Path, help="Write baseline snapshot to this .pt path.")
    group.add_argument("--verify", type=Path, help="Verify current code against this .pt path.")
    parser.add_argument("--tol", type=float, default=1e-5, help="Max allowed absolute difference.")
    args = parser.parse_args()
    if args.record is not None:
        _record(args.record)
    else:
        _verify(args.verify, args.tol)


if __name__ == "__main__":
    main()
