"""The lean trainer: orchestrates device setup, model, data, epoch runs, eval, and checkpoints."""

from __future__ import annotations

import argparse
import math

import torch
from loguru import logger
from torch import nn
from torch.amp import GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from Halo_VLA.training.amp_precision import resolve_amp_dtype
from Halo_VLA.training.checkpoint_manager import CheckpointManager
from Halo_VLA.training.consistency_builder import build_consistency_term
from Halo_VLA.training.ddp_session import DDPSession
from Halo_VLA.training.dual_system_step import DualSystemTrainingStep
from Halo_VLA.training.epoch_runner import EpochRunner, EpochRunnerConfig
from Halo_VLA.training.evaluator import VLAEvaluator
from Halo_VLA.training.model_ema import ModelEMA
from Halo_VLA.training.model_factory import ModelFactory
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
    if args.dataset == "egocentric":
        return "PRETRAIN"
    if args.dataset == "simulation_bc":
        return "MIDTRAIN"
    return getattr(args, "hf_stage", "train").upper()


def _prepare_dataloaders(args: argparse.Namespace, model: nn.Module, config, session: DDPSession):
    """Build sharded training loader and optional validation loader."""
    language = getattr(model, "language", None)
    train_loader = build_train_dataloader(
        args, config.img_size, language.tokenizer if language else None
    )
    dataset_label = _dataset_label(train_loader.dataset, args)
    tokenizer = train_loader.dataset.tokenizer
    val_loader = None
    if args.val_fraction > 0:
        if args.dataset == "simulation_bc":
            from Halo_VLA.dataloader.simulation_bc_dataset import build_simulation_bc_dataloader

            val_samples = max(1, int((args.max_samples or 100) * args.val_fraction))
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
    decay_params = [p for p in trainable_params if p.ndim >= 2]
    no_decay_params = [p for p in trainable_params if p.ndim < 2]
    param_groups = [
        {"params": decay_params, "weight_decay": args.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    optimizer = AdamW(param_groups, lr=args.lr)
    updates_per_epoch = math.ceil(len(train_loader) / accumulate_steps)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs * updates_per_epoch))
    scaler = GradScaler(device.type, enabled=use_scaler)

    checkpoints = CheckpointManager(args.ckpt_dir, keep_last=args.keep_ckpts)
    if args.config and session.is_main:
        from Halo_VLA.config.run_config import save_resolved_config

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
    elif getattr(args, "init_from", None):
        from Halo_VLA.utils.warm_start_loader import WarmStartLoader

        WarmStartLoader.warm_start_optional(network, args.init_from, config=config)

    ema_decay = float(getattr(args, "ema_decay", 0.999))
    ema = ModelEMA(network, decay=ema_decay) if ema_decay > 0.0 else None

    step_module = _build_step_module(args, config, device, model, dual, global_step)
    train_step = session.wrap(step_module, find_unused_parameters=True)
    records = TrainingLogger(args, session.is_main)
    evaluator = VLAEvaluator(max_batches=args.eval_max_batches, flow_steps=args.eval_flow_steps)

    model.train()
    saved_at_step = global_step
    epoch_viz = EpochVisualizer(
        generate_text=getattr(args, "vis_generate_text", True),
        sim_task=getattr(args, "sim_task", "transfer"),
        sim_num_tasks=getattr(args, "sim_num_tasks", 50),
    )
    stage_label = _stage_label(args)
    if (
        (getattr(args, "vis_every_epoch", True) or getattr(args, "vis_after_training", False))
        and getattr(args, "vis_rollout_task", True)
        and session.is_main
        and dual is None
    ):
        epoch_viz.capture_baseline(
            model=model,
            tokenizer=tokenizer,
            device=device,
            model_name=getattr(config, "llm_backbone", None) or "HALE-WAM",
            amp_dtype=amp_dtype,
        )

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
        if getattr(args, "vis_every_epoch", True) and session.is_main:
            records.epoch_params(epoch, network)
            if dual is None:
                records.epoch_tpv(epoch, model, last_batch)
            epoch_viz.render_epoch(
                checkpoints.directory,
                epoch,
                global_step,
                model=model if dual is None else None,
                tokenizer=tokenizer,
                batch=last_batch,
                device=device,
                pace=args.vis_pace,
                diffusion_steps=args.vis_diffusion_steps,
                quadrant=getattr(args, "vis_quadrant", True),
                rollout_model_view=getattr(args, "vis_rollout_model_view", True),
                rollout_task=getattr(args, "vis_rollout_task", True),
                amp_dtype=amp_dtype,
                stage_label=stage_label,
                dataset=dataset_label,
            )
        epoch_metric = epoch_averages["total"]
        if val_loader is not None and epoch % args.eval_every == 0:
            if session.is_main:
                from contextlib import nullcontext

                eval_ctx = ema.apply(network) if ema is not None else nullcontext()
                with eval_ctx:
                    val_metrics = evaluator.run(
                        step_module, val_loader, device, amp=use_amp, amp_dtype=amp_dtype
                    )
                records.validation(epoch, val_metrics)
                if isinstance(val_metrics, dict) and "total" in val_metrics:
                    epoch_metric = float(val_metrics["total"])
            session.barrier()

        is_checkpoint_due = (
            args.save_every > 0 and global_step // args.save_every > saved_at_step // args.save_every
        )
        if session.is_main:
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
            records.epoch_params(args.epochs, network)
            if dual is None:
                records.epoch_tpv(args.epochs, model, last_batch)
            epoch_viz.render_epoch(
                checkpoints.directory,
                args.epochs,
                global_step,
                model=model if dual is None else None,
                tokenizer=tokenizer,
                batch=last_batch,
                device=device,
                pace=args.vis_pace,
                diffusion_steps=args.vis_diffusion_steps,
                quadrant=getattr(args, "vis_quadrant", True),
                rollout_model_view=getattr(args, "vis_rollout_model_view", True),
                rollout_task=getattr(args, "vis_rollout_task", True),
                amp_dtype=amp_dtype,
                stage_label=stage_label,
                dataset=dataset_label,
            )

    logger.info("Training complete.")
    records.close()
    session.barrier()
    session.close()
