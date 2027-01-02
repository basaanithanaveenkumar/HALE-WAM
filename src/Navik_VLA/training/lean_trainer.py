"""The lean trainer: orchestrates device setup, model, data, epoch runs, eval, and checkpoints."""

from __future__ import annotations

import argparse
import math
from contextlib import nullcontext

import torch
from loguru import logger
from torch import nn
from torch.amp import GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR

from Navik_VLA.training.amp_precision import resolve_amp_dtype
from Navik_VLA.training.checkpoint_manager import CheckpointManager
from Navik_VLA.training.ddp_session import DDPSession
from Navik_VLA.training.engine.training_dataloader_builder import TrainingDataloaderBuilder
from Navik_VLA.training.engine.training_setup_builder import TrainingSetupBuilder
from Navik_VLA.training.engine.training_summary_writer import TrainingSummaryWriter
from Navik_VLA.training.epoch_runner import EpochRunner, EpochRunnerConfig
from Navik_VLA.training.evaluator import VLAEvaluator
from Navik_VLA.training.model_factory import ModelFactory
from Navik_VLA.training.optimizers import OptimizerFactory
from Navik_VLA.training.train_dataloaders import build_train_dataloader
from Navik_VLA.training.training_logger import TrainingLogger
from Navik_VLA.training.webdataset_cli import WebDatasetCliOptions

_dataset_label = TrainingDataloaderBuilder.dataset_label
_stage_label = TrainingDataloaderBuilder.stage_label
_build_step_module = TrainingDataloaderBuilder.build_step_module


def _prepare_dataloaders(args: argparse.Namespace, model: nn.Module, config, session: DDPSession):
    """Build sharded train/val loaders (delegates while honoring module-level patches)."""
    return TrainingDataloaderBuilder.prepare_dataloaders(
        args,
        model,
        config,
        session,
        loader_fn=build_train_dataloader,
        wds_options=WebDatasetCliOptions,
    )


def train_lean(args: argparse.Namespace) -> None:
    """Train as described by ``args`` (see :func:`~Navik_VLA.training.train_arg_parser.parse_args`)."""
    session = DDPSession.start(args.device)
    device = session.device
    precision_mode = getattr(args, "precision", "auto")
    amp_dtype, use_scaler = resolve_amp_dtype(precision_mode, device)
    use_amp = amp_dtype is not None
    if not session.is_main:
        logger.remove()
    dtype_label = str(amp_dtype).replace("torch.", "") if amp_dtype is not None else "float32"
    logger.info("Device: {}  |  processes: {}  |  precision: {} ({})", device, session.world_size, precision_mode, dtype_label)

    if args.seed is not None:
        torch.manual_seed(args.seed)
    factory = ModelFactory(args)
    config = factory.config()
    model, dual = factory.build(config, device)
    network = dual if dual is not None else model
    if not args.resume and getattr(args, "init_from", None):
        from Navik_VLA.training.warm_start_loader import WarmStartLoader

        WarmStartLoader.warm_start_optional(network, args.init_from, config=config)
    vp = getattr(model, "meanflow_visual_predictor", None)
    if args.webdataset and vp is not None and getattr(vp, "dino_encoder", None) is not None:
        vp.dino_encoder = None  # shards store future_dino_targets; free teacher from training VRAM
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if dual is not None and args.vis_every > 0:
        logger.warning("training GIFs need Navik-VLA's own heads; disabled for --dual_system")
        args.vis_every = 0

    train_loader, val_loader, tokenizer, dataset_label, source_dataset = _prepare_dataloaders(args, model, config, session)
    accumulate_steps = max(1, args.grad_accum_steps)
    trainable_params = (
        dual.optimizer_parameters() if dual is not None else [p for p in model.parameters() if p.requires_grad]
    )
    logger.info("trainable parameters: {:,} / {:,}", sum(p.numel() for p in trainable_params), sum(p.numel() for p in network.parameters()))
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
        from Navik_VLA.core.config.run_config import save_resolved_config

        save_resolved_config(args.config, checkpoints.directory / "run_config.yaml", argv=getattr(args, "argv", None))
    start_epoch, global_step = 1, 0
    if args.resume:
        start_epoch, global_step = checkpoints.resume(args.resume, device, config, network, optimizer, scheduler, scaler)

    ema = TrainingSetupBuilder.build_ema(args, network, trainable_params, device)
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
    last_batch = None
    gpu_monitor = TrainingSetupBuilder.build_gpu_monitor(args, session.is_main, device)

    def _phase(name: str):
        return gpu_monitor.phase(name) if gpu_monitor is not None else nullcontext()

    epoch_viz = TrainingSetupBuilder.build_epoch_visualizer(args)
    stage_label = _stage_label(args)
    TrainingSetupBuilder.maybe_capture_baseline(
        epoch_viz, args, is_main=session.is_main, dual=dual, model=model, tokenizer=tokenizer,
        device=device, config=config, amp_dtype=amp_dtype, stage_label=stage_label,
        checkpoint_dir=checkpoints.directory, gpu_monitor=gpu_monitor,
    )
    calibration_cache = TrainingSetupBuilder.build_calibration_cache(
        args, source_dataset, dataset_label, config, device, gpu_monitor
    )
    temporal_curriculum = TrainingSetupBuilder.build_temporal_curriculum(args)
    eval_every_steps = int(getattr(args, "eval_every_steps", 0) or 0)

    def _run_mid_epoch_val(cur_step: int, cur_epoch: int) -> None:
        if val_loader is None or not session.is_main:
            return
        with (ema.apply(network) if ema is not None else nullcontext()):
            val_metrics = evaluator.run(step_module, val_loader, device, amp=use_amp, amp_dtype=amp_dtype, calibration_cache=calibration_cache)
        records.validation_step(cur_step, cur_epoch, val_metrics)

    runner = EpochRunner(
        EpochRunnerConfig(
            session=session, device=device, amp_dtype=amp_dtype, use_amp=use_amp,
            accumulate_steps=accumulate_steps, grad_clip=args.grad_clip,
            checkpoint_dir=checkpoints.directory, dataset_label=dataset_label, args=args,
            calibration_cache=calibration_cache, gpu_monitor=gpu_monitor,
            temporal_curriculum=temporal_curriculum, total_epochs=args.epochs,
            eval_every_steps=eval_every_steps,
            val_callback=_run_mid_epoch_val if (val_loader is not None and eval_every_steps > 0) else None,
        ),
        records,
    )

    for epoch in range(start_epoch, args.epochs + 1):
        global_step, epoch_averages, last_batch = runner.run_epoch(
            epoch, global_step, train_loader, model=model, dual=dual, train_step=train_step,
            trainable_params=trainable_params, optimizer=optimizer, scheduler=scheduler,
            scaler=scaler, tokenizer=tokenizer, ema=ema,
        )
        if session.is_main and dual is None and getattr(step_module, "consistency", None) is not None:
            with _phase("viz_eval_checkpoint"):
                records.epoch_depth_action(epoch, model, step_module.consistency, last_batch, device=device, amp_dtype=amp_dtype)
        epoch_metric = epoch_averages["total"]
        if val_loader is not None and epoch % args.eval_every == 0:
            if session.is_main:
                with _phase("viz_eval_checkpoint"):
                    with (ema.apply(network) if ema is not None else nullcontext()):
                        val_metrics = evaluator.run(step_module, val_loader, device, amp=use_amp, amp_dtype=amp_dtype, calibration_cache=calibration_cache)
                    records.validation(epoch, val_metrics)
                    if isinstance(val_metrics, dict):
                        if args.dataset in ("egocentric", "airbot_mmk2", "pretrain_mix") and "val/next_action_prediction_error_l1_0_3s" in val_metrics:
                            epoch_metric = float(val_metrics["val/next_action_prediction_error_l1_0_3s"])
                        elif "val/loss_total" in val_metrics:
                            epoch_metric = float(val_metrics["val/loss_total"])
            session.barrier()
        is_checkpoint_due = args.save_every > 0 and global_step // args.save_every > saved_at_step // args.save_every
        if session.is_main:
            with _phase("viz_eval_checkpoint"):
                checkpoints.save(
                    epoch, global_step, config, network, optimizer, scheduler, scaler,
                    metric=epoch_metric, write_epoch_ckpt=(is_checkpoint_due or epoch == args.epochs), ema=ema,
                )
        if is_checkpoint_due:
            saved_at_step = global_step
        if getattr(args, "vis_every_epoch", True) and session.is_main:
            with _phase("viz_eval_checkpoint"):
                TrainingSummaryWriter.render_epoch_visuals(
                    epoch_viz, checkpoints.directory, epoch, global_step, args=args, model=model, dual=dual,
                    network=network, records=records, tokenizer=tokenizer, last_batch=last_batch,
                    device=device, amp_dtype=amp_dtype, stage_label=stage_label,
                    dataset_label=dataset_label, source_dataset=source_dataset,
                )

    TrainingSummaryWriter.finalize(
        args=args, is_main=session.is_main, checkpoint_dir=checkpoints.directory, epoch_viz=epoch_viz,
        model=model, dual=dual, network=network, records=records, train_loader=train_loader,
        tokenizer=tokenizer, last_batch=last_batch, global_step=global_step, device=device,
        amp_dtype=amp_dtype, stage_label=stage_label, dataset_label=dataset_label,
        source_dataset=source_dataset, gpu_monitor=gpu_monitor,
    )
    logger.info("Training complete.")
    if calibration_cache is not None:
        calibration_cache.release()
    records.close()
    if log_sink_id is not None:
        logger.remove(log_sink_id)
    session.barrier()
    session.close()
