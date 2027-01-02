"""Builder for the optional depth-action consistency loss term."""

from __future__ import annotations

import argparse

import torch
from loguru import logger


def build_consistency_term(args: argparse.Namespace, config, device: torch.device):
    """Build :class:`DepthActionConsistency` when enabled and depth + kinematics are present.

    Args:
        args: parsed training arguments.
        config: resolved model configuration.
        device: target device for the consistency module.

    Returns:
        Configured ``DepthActionConsistency`` module on ``device``, or ``None`` if disabled
        or the dataset lacks depth labels / kinematics.
    """
    if not args.consistency_enabled:
        return None
    from Navik_VLA.training.train_dataloaders import consistency_data_ready

    if not consistency_data_ready(args):
        logger.info(
            "depth-action consistency waiting on depth labels + kinematics "
            "(active for simulation_bc or sim-replayed droid), idle for dataset={}",
            args.dataset,
        )
        return None
    from Navik_VLA.nn.models.consistency import DepthActionConsistency

    shared_kwargs = {
        "weight": args.consistency_weight,
        "warmup_steps": args.consistency_warmup_steps,
        "ramp_steps": args.consistency_ramp_steps,
        "detach_depth": args.consistency_detach_depth,
        "tolerance": args.consistency_tolerance_cm / 100,
        "delta": args.consistency_delta_cm / 100,
        "dynamic_threshold": args.consistency_dynamic_threshold_cm / 100,
        "visibility_tolerance": args.consistency_visibility_tolerance_cm / 100,
        "grad_accum_steps": max(1, int(getattr(args, "grad_accum_steps", 1))),
    }
    if args.dataset == "simulation_bc":
        from Navik_VLA.data.datasets.simulation_bc_dataset import SimulationBCDataset

        consistency_cams = tuple(
            getattr(args, "sim_predict_cameras", None)
            or getattr(args, "sim_cameras", ("overhead_cam",))
        )
        task_kind = str(getattr(args, "sim_task", "transfer"))
        tree, rigs, action_scale = SimulationBCDataset.consistency_metadata(
            config.img_size, cameras=consistency_cams, task_kind=task_kind
        )
        frame_action_steps = None
        pred_h = getattr(args, "prediction_horizon_seconds", None)
        if pred_h is not None and pred_h > 0:
            from Navik_VLA.data.datasets.horizon_sampler import HorizonWindowSampler
            from Navik_VLA.simulation.config.env_config import EnvConfig
            from Navik_VLA.simulation.tasks.roboeval_task_suite import RoboEvalTaskSuite

            policy_dt = 0.05 if task_kind in RoboEvalTaskSuite.SPECS else float(EnvConfig().policy_dt)
            per_cam_fut = max(1, args.num_predict_frames // max(1, len(consistency_cams)))
            sampler = HorizonWindowSampler(
                fps=1.0 / policy_dt,
                prediction_horizon_seconds=float(pred_h),
                history_horizon_seconds=getattr(args, "history_horizon_seconds", None),
                stride_horizon_seconds=getattr(args, "stride_horizon_seconds", None),
                num_sample_frames=args.moma_num_frames,
                num_predict_frames=per_cam_fut,
                action_horizon=config.action_chunk_size,
            )
            dt_steps = sampler.pred_frames / max(1, config.action_chunk_size)
            action_scale = action_scale * float(dt_steps)
            frame_action_steps = sampler.frame_action_steps(per_cam_fut)
        term = DepthActionConsistency(
            tree,
            rigs,
            args.moma_frame_stride,
            config.action_chunk_size,
            action_mode="delta",
            action_scale=action_scale,
            frame_action_steps=frame_action_steps,
            **shared_kwargs,
        )
        logger.info(
            "depth-action consistency enabled on simulation_bc ({}): "
            "weight {} after {} warm-up steps",
            ", ".join(consistency_cams),
            args.consistency_weight,
            args.consistency_warmup_steps,
        )
        return term.to(device)

    cameras = args.droid_cameras or [args.droid_camera]
    term = DepthActionConsistency.from_dataset(
        args.droid_data_root,
        cameras,
        args.moma_frame_stride,
        config.action_chunk_size,
        **shared_kwargs,
    )
    logger.info(
        "depth-action consistency on {} camera(s): weight {} after {} warm-up steps",
        len(cameras),
        args.consistency_weight,
        args.consistency_warmup_steps,
    )
    return term.to(device)
