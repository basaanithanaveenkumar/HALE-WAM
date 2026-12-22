"""The lean trainer: orchestrates device setup, model, data, epoch runs, eval, and checkpoints."""

from __future__ import annotations

import argparse
import math
from contextlib import nullcontext
from pathlib import Path

import torch
from loguru import logger
from torch import nn
from torch.amp import GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR

from Halo_VLA.data.camera import SessionCalibrationCache
from Halo_VLA.logging_utils.gpu_utilization_monitor import GpuUtilizationMonitor
from Halo_VLA.training.amp_precision import resolve_amp_dtype
from Halo_VLA.training.checkpoint_manager import CheckpointManager
from Halo_VLA.training.consistency_builder import build_consistency_term
from Halo_VLA.training.ddp_session import DDPSession
from Halo_VLA.training.dual_system_step import DualSystemTrainingStep
from Halo_VLA.training.epoch_runner import EpochRunner, EpochRunnerConfig
from Halo_VLA.training.evaluator import VLAEvaluator
from Halo_VLA.training.model_ema import ModelEMA
from Halo_VLA.training.model_factory import ModelFactory
from Halo_VLA.training.optimizers import OptimizerFactory
from Halo_VLA.training.train_dataloaders import build_train_dataloader
from Halo_VLA.training.training_logger import TrainingLogger
from Halo_VLA.training.training_step import HaloVLATrainingStep
from Halo_VLA.training.validation_split import split_validation
from Halo_VLA.training.webdataset_cli import WebDatasetCliOptions
from Halo_VLA.visualization.epoch_visualizer import EpochVisualizer


def _dataset_label(dataset, args: argparse.Namespace) -> str:
    """Return a human-readable dataset name for visualization headers."""
    for attr in ("repo_id", "dataset_name"):
        value = getattr(dataset, attr, None)
        if isinstance(value, str) and value:
            return value
    return str(getattr(args, "dataset", "") or "")


def _stage_label(args: argparse.Namespace) -> str:
    """Return the training stage tag shown on per-epoch rollout films."""
    if args.dataset in ("egocentric", "airbot_mmk2", "pretrain_mix"):
        return "PRETRAIN"
    if args.dataset == "simulation_bc":
        return "MIDTRAIN"
    return getattr(args, "hf_stage", "train").upper()


def _prepare_dataloaders(args: argparse.Namespace, model: nn.Module, config, session: DDPSession):
    """Build sharded training loader and optional validation loader."""
    language = getattr(model, "language", None)
    is_streaming_split = args.val_fraction > 0 and args.dataset in ("egocentric", "airbot_mmk2", "pretrain_mix")
    val_loader = None
    if is_streaming_split:
        from Halo_VLA.data.datasets.episode_split import EpisodeSplit

        train_split = EpisodeSplit("train", float(args.val_fraction), int(args.val_seed))
        val_split = EpisodeSplit("val", float(args.val_fraction), int(args.val_seed))
        saved_val_fraction = args.val_fraction
        args.val_fraction = 0.0
        try:
            train_loader = build_train_dataloader(
                args, config.img_size, language.tokenizer if language else None
            )
            val_loader = build_train_dataloader(
                args, config.img_size, language.tokenizer if language else None
            )
        finally:
            args.val_fraction = saved_val_fraction
        for ds_obj in getattr(train_loader.dataset, "datasets", [train_loader.dataset]):
            ds_obj.episode_split = train_split
        for ds_obj in getattr(val_loader.dataset, "datasets", [val_loader.dataset]):
            ds_obj.episode_split = val_split
        logger.info(
            "validation split: episode-disjoint {} (val_fraction={}, seed={})",
            args.dataset, args.val_fraction, args.val_seed,
        )
    else:
        train_loader = build_train_dataloader(
            args, config.img_size, language.tokenizer if language else None
        )
    dataset_label = _dataset_label(train_loader.dataset, args)
    tokenizer = train_loader.dataset.tokenizer
    if args.val_fraction > 0 and not is_streaming_split:
        if args.dataset == "simulation_bc":
            from Halo_VLA.data.datasets.simulation_bc_dataset import build_simulation_bc_dataloader

            val_samples = max(1, int((args.max_samples or 100) * args.val_fraction))
            def _horizon_arg(name: str) -> float | None:
                value = getattr(args, name, None)
                return float(value) if value is not None and value > 0 else None

            val_loader = build_simulation_bc_dataloader(
                batch_size=args.batch_size,
                tokenizer=tokenizer,
                img_size=config.img_size,
                max_seq_len=args.max_seq_len,
                action_dim=args.action_dim,
                state_dim=args.state_dim,
                num_sample_frames=args.moma_num_frames,
                num_predict_frames=args.num_predict_frames,
                frame_stride=args.moma_frame_stride,
                prediction_horizon_seconds=_horizon_arg("prediction_horizon_seconds"),
                history_horizon_seconds=_horizon_arg("history_horizon_seconds"),
                stride_horizon_seconds=_horizon_arg("stride_horizon_seconds"),
                action_horizon=args.action_chunk_size,
                max_samples=val_samples,
                action_tokens=args.action_decoding != "flow",
                action_token_bins=args.action_token_bins,
                action_token_steps=args.action_token_steps or args.action_chunk_size,
                camera_source=getattr(args, "camera_source", "auto"),
                cameras=tuple(getattr(args, "sim_cameras", ("overhead_cam",))),
                predict_cameras=(
                    tuple(args.sim_predict_cameras)
                    if getattr(args, "sim_predict_cameras", None)
                    else None
                ),
                task_kind=getattr(args, "sim_task", "transfer"),
                num_tasks=getattr(args, "sim_num_tasks", 50),
                seed=args.val_seed + 10000,
                prompt_template=getattr(args, "prompt_template", "auto"),
                llm_backbone=getattr(args, "llm_backbone", None),
            )
            logger.info("validation split: simulation_bc disjoint seed={} ({} val samples)", args.val_seed + 10000, val_samples)
        else:
            train_loader, val_loader = split_validation(
                train_loader, args.val_fraction, seed=args.val_seed
            )
            logger.info(
                "validation split: {} train / {} val samples",
                len(train_loader.dataset),
                len(val_loader.dataset),
            )
    train_loader = WebDatasetCliOptions.prepare_loader(train_loader, args)
    train_loader = session.shard_loader(train_loader, shuffle=True)
    logger.info(
        "Dataset size: {}  |  Batches per process: {}",
        len(train_loader.dataset),
        len(train_loader),
    )
    return train_loader, val_loader, tokenizer, dataset_label


def _build_step_module(
    args: argparse.Namespace,
    config,
    device: torch.device,
    model: nn.Module,
    dual: nn.Module | None,
    global_step: int,
) -> nn.Module:
    """Create the single-step forward+loss module wrapped by DDP."""
    if dual is not None:
        dual.set_training_step(global_step)
        return DualSystemTrainingStep(dual)
    return HaloVLATrainingStep(
        model,
        consistency=build_consistency_term(args, config, device),
        action_loss_weight=args.action_loss_weight,
        visual_loss_weight=config.visual_loss_weight,
        ssim_weight=args.ssim_weight,
        temporal_weight=args.temporal_weight,
    )


def train_lean(args: argparse.Namespace) -> None:
    """Train as described by ``args`` (see :func:`~Halo_VLA.training.train_arg_parser.parse_args`)."""
    session = DDPSession.start(args.device)
    device = session.device
    precision_mode = getattr(args, "precision", "auto")
    amp_dtype, use_scaler = resolve_amp_dtype(precision_mode, device)
    use_amp = amp_dtype is not None
    if not session.is_main:
        logger.remove()
    dtype_label = str(amp_dtype).replace("torch.", "") if amp_dtype is not None else "float32"
    logger.info(
        "Device: {}  |  processes: {}  |  precision: {} ({})",
        device,
        session.world_size,
        precision_mode,
        dtype_label,
    )

    if args.seed is not None:
        torch.manual_seed(args.seed)
    factory = ModelFactory(args)
    config = factory.config()
    model, dual = factory.build(config, device)
    network = dual if dual is not None else model
    if not args.resume and getattr(args, "init_from", None):
        from Halo_VLA.training.warm_start_loader import WarmStartLoader

        WarmStartLoader.warm_start_optional(network, args.init_from, config=config)
    if dual is not None and args.vis_every > 0:
        logger.warning("training GIFs need Halo-VLA's own heads; disabled for --dual_system")
        args.vis_every = 0

    train_loader, val_loader, tokenizer, dataset_label = _prepare_dataloaders(
        args, model, config, session
    )

    accumulate_steps = max(1, args.grad_accum_steps)
    trainable_params = (
        dual.optimizer_parameters()
        if dual is not None
        else [param for param in model.parameters() if param.requires_grad]
    )
    logger.info(
        "trainable parameters: {:,} / {:,}",
        sum(param.numel() for param in trainable_params),
        sum(param.numel() for param in network.parameters()),
    )
    logger.info(
        "effective batch: {} per process x {} accumulation steps x {} processes = {}",
        args.batch_size,
        accumulate_steps,
        session.world_size,
        args.batch_size * accumulate_steps * session.world_size,
    )
    optimizer = OptimizerFactory.build(network, trainable_params, args)
    updates_per_epoch = math.ceil(len(train_loader) / accumulate_steps)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs * updates_per_epoch))
    scaler = GradScaler(device.type, enabled=use_scaler)

    checkpoints = CheckpointManager(args.ckpt_dir, keep_last=args.keep_ckpts)
    log_sink_id: int | None = None
    if session.is_main:
        log_path = checkpoints.directory / "train.log"
        log_sink_id = logger.add(log_path, level="INFO", mode="a", encoding="utf-8")
        logger.info("Persisting loguru training logs -> {}", log_path)
    if args.config and session.is_main:
        from Halo_VLA.core.config.run_config import save_resolved_config

        save_resolved_config(
            args.config,
            checkpoints.directory / "run_config.yaml",
            argv=getattr(args, "argv", None),
        )
    start_epoch, global_step = 1, 0
    if args.resume:
        start_epoch, global_step = checkpoints.resume(
            args.resume, device, config, network, optimizer, scheduler, scaler
        )

    ema_decay = float(getattr(args, "ema_decay", 0.999))
    ema = ModelEMA(network, decay=ema_decay) if ema_decay > 0.0 else None

    step_module = _build_step_module(args, config, device, model, dual, global_step)
    train_step = session.wrap(step_module, find_unused_parameters=True)
    records = TrainingLogger(args, session.is_main)
    if session.is_main and (checkpoints.directory / "run_config.yaml").is_file():
        records.log_config(checkpoints.directory / "run_config.yaml")
    evaluator = VLAEvaluator(
        max_batches=args.eval_max_batches,
        flow_steps=args.eval_flow_steps,
        prediction_horizon_seconds=float(getattr(args, "prediction_horizon_seconds", None) or 3.0),
    )

    model.train()
    saved_at_step = global_step
    gpu_monitor: GpuUtilizationMonitor | None = None
    if session.is_main and getattr(args, "gpu_monitor", False):
        gpu_monitor = GpuUtilizationMonitor(
            device=device,
            gap_threshold_pct=float(getattr(args, "gpu_gap_threshold", 20.0)),
        ).start()

    def _phase(name: str):
        return gpu_monitor.phase(name) if gpu_monitor is not None else nullcontext()

    epoch_viz = EpochVisualizer(
        generate_text=getattr(args, "vis_generate_text", True),
        sim_task=getattr(args, "sim_task", "transfer"),
        sim_num_tasks=getattr(args, "sim_num_tasks", 50),
        prediction_horizon_seconds=float(getattr(args, "prediction_horizon_seconds", None) or 3.0),
        history_horizon_seconds=float(getattr(args, "history_horizon_seconds", None) or 1.0),
        num_sample_frames=int(getattr(args, "moma_num_frames", 3) or 3),
        sim_cameras=tuple(getattr(args, "sim_cameras", ("overhead_cam",))),
        gripper_init_offset=tuple(getattr(args, "vis_gripper_init_offset", (0.0, 0.0, 0.0))),
    )
    stage_label = _stage_label(args)
    if (
        (getattr(args, "vis_every_epoch", True) or getattr(args, "vis_after_training", False))
        and getattr(args, "vis_rollout_task", True)
        and session.is_main
        and dual is None
    ):
        with _phase("viz_eval_checkpoint"):
            epoch_viz.capture_baseline(
                model=model,
                tokenizer=tokenizer,
                device=device,
                model_name=getattr(config, "llm_backbone", None) or "HALE-WAM",
                amp_dtype=amp_dtype,
            )
            if stage_label == "PRETRAIN" and getattr(epoch_viz, "_baseline_recording", None) is not None:
                from Halo_VLA.visualization.rollout.stage_progression_film import (
                    StageProgressionFilm,
                )

                StageProgressionFilm.record_stage(
                    checkpoints.directory / "before_pretrain",
                    "before_pretrain",
                    epoch_viz._baseline_recording.frames,
                )

    calibration_cache: SessionCalibrationCache | None = None
    camera_source = getattr(args, "camera_source", "auto")
    if (
        args.dataset == "egocentric"
        and camera_source != "none"
        and not getattr(train_loader.dataset, "run_geocalib_in_workers", True)
    ):
        has_native_intrinsics = (
            hasattr(train_loader.dataset, "has_dataset_intrinsics")
            and train_loader.dataset.has_dataset_intrinsics()
        )
        if has_native_intrinsics:
            logger.info(
                "Dataset {} provides per-frame observation.intrinsics; skipping GeoCalib precalibration",
                dataset_label,
            )
        else:
            with _phase("cache_precompute"):
                calibration_cache = SessionCalibrationCache(
                    weights=getattr(args, "geocalib_weights", "pinhole"),
                    device=device,
                    img_mean=tuple(getattr(config, "img_mean", (0.485, 0.456, 0.406))),
                    img_std=tuple(getattr(config, "img_std", (0.229, 0.224, 0.225))),
                    img_size=config.img_size,
                )
                calibration_cache.precalibrate_dataset(train_loader.dataset, release_after=True)

    dino_cache = None
    vp = getattr(model, "meanflow_visual_predictor", None)
    if (
        vp is not None
        and getattr(vp, "targets", None) is not None
        and vp.targets.has_dino
        and hasattr(train_loader.dataset, "iter_dino_future_frames")
    ):
        from Halo_VLA.nn.models.visual_prediction.dino_target_cache import DinoTargetCache

        with _phase("cache_precompute"):
            dino_patch = (
                config.dit_patch_size
                if getattr(vp, "uses_dino_latent_dit", False)
                else vp.dit_rgb.patch_size
            )
            side = config.img_size // max(1, dino_patch)
            transfer_encoder = getattr(vp, "dino_encoder", None)
            if transfer_encoder is not None:
                vp.dino_encoder = None
            dino_cache = DinoTargetCache(
                Path("data/cache/dino"),
                model_name=getattr(config, "dino_model_name", "vit_small_patch14_dinov2"),
                pretrained=bool(getattr(config, "dino_pretrained", True)),
                img_size=config.img_size,
                rows=side,
                cols=side,
                device=device,
                img_mean=tuple(getattr(config, "img_mean", (0.485, 0.456, 0.406))),
                img_std=tuple(getattr(config, "img_std", (0.229, 0.224, 0.225))),
                encoder=transfer_encoder,
                fallback_dirs=[Path(args.ckpt_dir) / "dino_cache"],
            )
            dino_manifest = f"{args.dataset}|{args.max_samples}|{getattr(args, 'max_episodes', None)}|{config.img_size}|{side}|{args.num_predict_frames}"
            dino_cache.precompute_dataset(train_loader.dataset, release_after=True, manifest_id=dino_manifest)

    da3_cache = None
    if (
        vp is not None
        and getattr(vp, "targets", None) is not None
        and (vp.targets.has_depth or vp.targets.has_depth_residual)
        and hasattr(train_loader.dataset, "iter_depth_frames")
    ):
        from Halo_VLA.data.generation.geometry.da3_depth_cache import DA3DepthCache

        with _phase("cache_precompute"):
            da3_cache = DA3DepthCache(
                Path("data/cache/da3"),
                device=device,
                img_mean=tuple(getattr(config, "img_mean", (0.485, 0.456, 0.406))),
                img_std=tuple(getattr(config, "img_std", (0.229, 0.224, 0.225))),
                fallback_dirs=[Path(args.ckpt_dir) / "da3_cache"],
            )
            da3_manifest = f"{args.dataset}|{args.max_samples}|{getattr(args, 'max_episodes', None)}|{config.img_size}|{args.num_predict_frames}"
            da3_cache.precompute_dataset(train_loader.dataset, release_after=True, manifest_id=da3_manifest)

    temporal_curriculum = None
    tc_cfg = getattr(args, "temporal_curriculum", None)
    if tc_cfg is not None and getattr(tc_cfg, "enabled", False):
        from Halo_VLA.data.datasets.temporal_curriculum import TemporalCurriculum

        temporal_curriculum = TemporalCurriculum(tc_cfg)
        logger.info(
            "TemporalCurriculum enabled: short_frames={} warmup={:.2f} cooldown={:.2f} eval_dt={}",
            tc_cfg.short_horizon_frames,
            tc_cfg.warmup_fraction,
            tc_cfg.cooldown_fraction,
            tc_cfg.eval_dt_seconds,
        )

    eval_every_steps = int(getattr(args, "eval_every_steps", 0) or 0)

    def _run_mid_epoch_val(cur_step: int, cur_epoch: int) -> None:
        if val_loader is None or not session.is_main:
            return
        eval_ctx = ema.apply(network) if ema is not None else nullcontext()
        with eval_ctx:
            val_metrics = evaluator.run(
                step_module, val_loader, device, amp=use_amp, amp_dtype=amp_dtype
            )
        records.validation_step(cur_step, cur_epoch, val_metrics)

    runner = EpochRunner(
        EpochRunnerConfig(
            session=session,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            accumulate_steps=accumulate_steps,
            grad_clip=args.grad_clip,
            checkpoint_dir=checkpoints.directory,
            dataset_label=dataset_label,
            args=args,
            calibration_cache=calibration_cache,
            dino_cache=dino_cache,
            da3_cache=da3_cache,
            gpu_monitor=gpu_monitor,
            temporal_curriculum=temporal_curriculum,
            total_epochs=args.epochs,
            eval_every_steps=eval_every_steps,
            val_callback=_run_mid_epoch_val if (val_loader is not None and eval_every_steps > 0) else None,
        ),
        records,
    )

    for epoch in range(start_epoch, args.epochs + 1):
        global_step, epoch_averages, last_batch = runner.run_epoch(
            epoch,
            global_step,
            train_loader,
            model=model,
            dual=dual,
            train_step=train_step,
            trainable_params=trainable_params,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            tokenizer=tokenizer,
            ema=ema,
        )
        if (
            session.is_main
            and dual is None
            and getattr(step_module, "consistency", None) is not None
        ):
            with _phase("viz_eval_checkpoint"):
                records.epoch_depth_action(
                    epoch,
                    model,
                    step_module.consistency,
                    last_batch,
                    device=device,
                    amp_dtype=amp_dtype,
                )
        if getattr(args, "vis_every_epoch", True) and session.is_main:
            with _phase("viz_eval_checkpoint"):
                viz_model = model if dual is None else getattr(dual, "system2", None)
                records.epoch_params(epoch, network)
                if dual is None:
                    records.epoch_tpv(epoch, model, last_batch)
                epoch_viz.render_epoch(
                    checkpoints.directory,
                    epoch,
                    global_step,
                    model=viz_model,
                    tokenizer=tokenizer,
                    batch=last_batch,
                    device=device,
                    pace=args.vis_pace,
                    diffusion_steps=args.vis_diffusion_steps,
                    quadrant=getattr(args, "vis_quadrant", True),
                    rollout_model_view=getattr(args, "vis_rollout_model_view", True),
                    world_model_action=getattr(args, "vis_world_model_action", True),
                    rollout_task=getattr(args, "vis_rollout_task", True),
                    attention_rollout=getattr(args, "vis_attention_rollout", True),
                    amp_dtype=amp_dtype,
                    stage_label=stage_label,
                    dataset=dataset_label,
                    train_dataset=train_loader.dataset,
                )
        epoch_metric = epoch_averages["total"]
        if val_loader is not None and epoch % args.eval_every == 0:
            if session.is_main:
                with _phase("viz_eval_checkpoint"):
                    eval_ctx = ema.apply(network) if ema is not None else nullcontext()
                    with eval_ctx:
                        val_metrics = evaluator.run(
                            step_module, val_loader, device, amp=use_amp, amp_dtype=amp_dtype
                        )
                    records.validation(epoch, val_metrics)
                    if isinstance(val_metrics, dict):
                        if (
                            args.dataset in ("egocentric", "airbot_mmk2", "pretrain_mix")
                            and "val/next_action_prediction_error_l1_0_3s" in val_metrics
                        ):
                            epoch_metric = float(val_metrics["val/next_action_prediction_error_l1_0_3s"])
                        elif "val/loss_total" in val_metrics:
                            epoch_metric = float(val_metrics["val/loss_total"])
            session.barrier()

        is_checkpoint_due = (
            args.save_every > 0 and global_step // args.save_every > saved_at_step // args.save_every
        )
        if session.is_main:
            with _phase("viz_eval_checkpoint"):
                checkpoints.save(
                    epoch,
                    global_step,
                    config,
                    network,
                    optimizer,
                    scheduler,
                    scaler,
                    metric=epoch_metric,
                    write_epoch_ckpt=(is_checkpoint_due or epoch == args.epochs),
                    ema=ema,
                )
        if is_checkpoint_due:
            saved_at_step = global_step

    if getattr(args, "vis_after_training", False) and not getattr(args, "vis_every_epoch", True) and session.is_main:
        if last_batch is None:
            last_batch = next(iter(train_loader), None)
        if last_batch is not None:
            with _phase("viz_eval_checkpoint"):
                viz_model = model if dual is None else getattr(dual, "system2", None)
                records.epoch_params(args.epochs, network)
                if dual is None:
                    records.epoch_tpv(args.epochs, model, last_batch)
                epoch_viz.render_epoch(
                    checkpoints.directory,
                    args.epochs,
                    global_step,
                    model=viz_model,
                    tokenizer=tokenizer,
                    batch=last_batch,
                    device=device,
                    pace=args.vis_pace,
                    diffusion_steps=args.vis_diffusion_steps,
                    quadrant=getattr(args, "vis_quadrant", True),
                    rollout_model_view=getattr(args, "vis_rollout_model_view", True),
                    world_model_action=getattr(args, "vis_world_model_action", True),
                    rollout_task=getattr(args, "vis_rollout_task", True),
                    attention_rollout=getattr(args, "vis_attention_rollout", True),
                    amp_dtype=amp_dtype,
                    stage_label=stage_label,
                    dataset=dataset_label,
                    train_dataset=train_loader.dataset,
                )

    if session.is_main and last_batch is not None:
        with _phase("viz_eval_checkpoint"):
            viz_model = model if dual is None else getattr(dual, "system2", None)
            if (
                viz_model is not None
                and getattr(args, "vis_attention_rollout", True)
                and not (checkpoints.directory / "attention_rollout.gif").is_file()
            ):
                try:
                    from Halo_VLA.visualization.attention_rollout_video import AttentionRolloutVideo

                    use_inference_rollout = bool(epoch_viz.last_episode_frames) and (
                        stage_label.upper() != "PRETRAIN" or str(dataset_label).startswith("simulation")
                    )
                    attn_frames = (
                        epoch_viz.last_episode_frames
                        if use_inference_rollout
                        else (epoch_viz.last_dataset_episode_frames or epoch_viz.last_episode_frames or None)
                    )
                    attn_instruction = (
                        epoch_viz.last_episode_instruction
                        if use_inference_rollout
                        else (epoch_viz.last_dataset_instruction or epoch_viz.last_episode_instruction or None)
                    )
                    AttentionRolloutVideo().render(
                        checkpoints.directory,
                        model=viz_model,
                        tokenizer=tokenizer,
                        batch=last_batch,
                        device=device,
                        stage_label=stage_label,
                        dataset=dataset_label,
                        amp_dtype=amp_dtype,
                        episode_frames=attn_frames,
                        instruction=attn_instruction,
                    )
                except Exception as exc:
                    logger.warning("AttentionRolloutVideo generation skipped: {}", exc)

            try:
                from Halo_VLA.visualization.rollout.stage_progression_film import (
                    StageProgressionFilm,
                )

                if epoch_viz.last_episode_frames:
                    StageProgressionFilm.record_stage(
                        checkpoints.directory,
                        f"after_{stage_label.lower()}",
                        epoch_viz.last_episode_frames,
                    )
                StageProgressionFilm.compose_for_experiment(checkpoints.directory)
            except Exception as exc:
                logger.warning("StageProgressionFilm composition skipped: {}", exc)

    if gpu_monitor is not None:
        gpu_monitor.stop()
        gpu_monitor.log_summary(logger_fn=logger, title=getattr(args, "run_variant", None) or "HALE-WAM")
        gpu_monitor.save_json(checkpoints.directory / "gpu_utilization.json")
        gpu_monitor.log_tensorboard(records.writer, step=global_step)

    logger.info("Training complete.")
    if calibration_cache is not None:
        calibration_cache.release()
    if da3_cache is not None:
        da3_cache.release()
    records.close()
    if log_sink_id is not None:
        logger.remove(log_sink_id)
    session.barrier()
    session.close()
