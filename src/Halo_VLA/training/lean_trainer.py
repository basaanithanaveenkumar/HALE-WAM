"""The lean trainer: the whole training run in one function you can read from top to bottom.

    1. join the process group (DDP when there is more than one process) and pick the device
    2. build the model
    3. build the data loaders
    4. optimizer, learning-rate schedule, loss scaling
    5. resume, if asked to
    6. loop: accumulate gradients over micro-batches, clip, update, log
    7. after every epoch: summary, validation, checkpoint
"""

from __future__ import annotations

import argparse
import math
import time
from contextlib import nullcontext

import torch
from loguru import logger
from torch import nn
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from Halo_VLA.training.checkpoint_manager import CheckpointManager
from Halo_VLA.training.ddp_session import DDPSession
from Halo_VLA.training.dual_system_step import DualSystemTrainingStep
from Halo_VLA.training.evaluator import VLAEvaluator
from Halo_VLA.training.model_factory import ModelFactory
from Halo_VLA.training.train_dataloaders import build_train_dataloader
from Halo_VLA.training.training_logger import TrainingLogger
from Halo_VLA.training.training_step import HaloVLATrainingStep
from Halo_VLA.training.training_visualization import generate_training_visualization
from Halo_VLA.training.validation_split import split_validation
from Halo_VLA.training.webdataset_cli import WebDatasetCliOptions
from Halo_VLA.visualization.epoch_visualizer import EpochVisualizer


def resolve_amp_dtype(precision: str, device: torch.device) -> tuple[torch.dtype | None, bool]:
    """Resolve ``(autocast_dtype, use_grad_scaler)`` for ``precision`` on ``device``.

    Measured on Apple M4 MPS (``torch 2.15``): ``bf16`` and ``fp16`` both converge monotonically,
    and ``bf16`` preserves float32 exponent range without GradScaler overflow, so ``auto`` selects
    ``bf16`` on MPS and on ``bf16``-capable CUDA GPUs, ``fp16`` + GradScaler on older CUDA, and
    ``fp32`` on CPU.
    """
    mode = (precision or "auto").lower()
    if mode == "fp32":
        return None, False
    if mode == "bf16":
        return torch.bfloat16, False
    if mode == "fp16":
        return torch.float16, device.type == "cuda"
    if device.type == "mps":
        return torch.bfloat16, False
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, False
        return torch.float16, True
    return None, False


def _build_consistency(args: argparse.Namespace, config, device: torch.device):
    """The depth-action consistency term when ``--consistency_enabled`` and sim depth + kinematics exist."""
    if not args.consistency_enabled:
        return None
    from Halo_VLA.training.train_dataloaders import consistency_data_ready

    if not consistency_data_ready(args):
        logger.info(
            "depth-action consistency waiting on depth labels + kinematics (active for simulation_bc or sim-replayed droid), idle for dataset={}",
            args.dataset,
        )
        return None
    from Halo_VLA.models.consistency import DepthActionConsistency

    if args.dataset == "simulation_bc":
        from Halo_VLA.dataloader.simulation_bc_dataset import SimulationBCDataset

        tree, rigs, action_scale = SimulationBCDataset.consistency_metadata(config.img_size)
        term = DepthActionConsistency(
            tree,
            rigs,
            args.moma_frame_stride,
            config.action_chunk_size,
            weight=args.consistency_weight,
            warmup_steps=args.consistency_warmup_steps,
            ramp_steps=args.consistency_ramp_steps,
            detach_depth=args.consistency_detach_depth,
            tolerance=args.consistency_tolerance_cm / 100,
            delta=args.consistency_delta_cm / 100,
            dynamic_threshold=args.consistency_dynamic_threshold_cm / 100,
            visibility_tolerance=args.consistency_visibility_tolerance_cm / 100,
            action_mode="delta",
            action_scale=action_scale,
        )
        logger.info(
            "depth-action consistency enabled on simulation_bc (overhead_cam): weight {} after {} warm-up steps",
            args.consistency_weight,
            args.consistency_warmup_steps,
        )
        return term.to(device)

    cameras = args.droid_cameras or [args.droid_camera]
    term = DepthActionConsistency.from_dataset(
        args.droid_data_root, cameras, args.moma_frame_stride, config.action_chunk_size,
        weight=args.consistency_weight, warmup_steps=args.consistency_warmup_steps,
        ramp_steps=args.consistency_ramp_steps, detach_depth=args.consistency_detach_depth,
        tolerance=args.consistency_tolerance_cm / 100, delta=args.consistency_delta_cm / 100,
        dynamic_threshold=args.consistency_dynamic_threshold_cm / 100,
        visibility_tolerance=args.consistency_visibility_tolerance_cm / 100,
    )
    logger.info("depth-action consistency on {} camera(s): weight {} after {} warm-up steps", len(cameras),
                args.consistency_weight, args.consistency_warmup_steps)
    return term.to(device)


def train_lean(args: argparse.Namespace) -> None:
    """Train as described by ``args`` (see :func:`~Halo_VLA.training.train_arg_parser.parse_args`)."""
    # 1. Process group and device. Only rank 0 prints.
    session = DDPSession.start(args.device)
    device = session.device
    precision_mode = getattr(args, "precision", "auto")
    amp_dtype, use_scaler = resolve_amp_dtype(precision_mode, device)
    amp = amp_dtype is not None
    if not session.is_main:
        logger.remove()
    dtype_label = str(amp_dtype).replace("torch.", "") if amp_dtype is not None else "float32"
    logger.info("Device: {}  |  processes: {}  |  precision: {} ({})", device, session.world_size, precision_mode, dtype_label)

    # 2. Model (HaloVLM, or a dual system around it). ``network`` is what is optimised and saved.
    if args.seed is not None:
        torch.manual_seed(args.seed)  # before the weights are drawn and the loader shuffles
    factory = ModelFactory(args)
    config = factory.config()
    model, dual = factory.build(config, device)
    network = dual if dual is not None else model
    if dual is not None and args.vis_every > 0:
        logger.warning("training GIFs need Halo-VLA's own heads; disabled for --dual_system")
        args.vis_every = 0

    # 3. Data. A pretrained LLM brings its own tokenizer, which the datasets must then use.
    language = getattr(model, "language", None)
    train_loader = build_train_dataloader(args, config.img_size, language.tokenizer if language else None)
    tokenizer = train_loader.dataset.tokenizer
    val_loader = None
    if args.val_fraction > 0:
        train_loader, val_loader = split_validation(train_loader, args.val_fraction, seed=args.val_seed)
        logger.info("validation split: {} train / {} val samples", len(train_loader.dataset), len(val_loader.dataset))
    train_loader = WebDatasetCliOptions.prepare_loader(train_loader, args)  # optional shards
    train_loader = session.shard_loader(train_loader, shuffle=True)         # each process its own part
    logger.info("Dataset size: {}  |  Batches per process: {}", len(train_loader.dataset), len(train_loader))

    # 4. Optimizer over trainable weights only. The schedule advances once per weight update.
    accumulate = max(1, args.grad_accum_steps)
    trainable = (dual.optimizer_parameters() if dual is not None
                 else [p for p in model.parameters() if p.requires_grad])
    logger.info("trainable parameters: {:,} / {:,}", sum(p.numel() for p in trainable),
                sum(p.numel() for p in network.parameters()))
    logger.info("effective batch: {} per process x {} accumulation steps x {} processes = {}",
                args.batch_size, accumulate, session.world_size, args.batch_size * accumulate * session.world_size)
    optimizer = AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    updates_per_epoch = math.ceil(len(train_loader) / accumulate)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs * updates_per_epoch))
    scaler = GradScaler(device.type, enabled=use_scaler)

    # 5. Output folder, a copy of the resolved config, and an optional resume.
    checkpoints = CheckpointManager(args.ckpt_dir, keep_last=args.keep_ckpts)
    if args.config and session.is_main:
        from Halo_VLA.config.run_config import save_resolved_config

        save_resolved_config(args.config, checkpoints.directory / "run_config.yaml", argv=getattr(args, "argv", None))
    start_epoch, global_step = 1, 0
    if args.resume:
        start_epoch, global_step = checkpoints.resume(
            args.resume, device, config, network, optimizer, scheduler, scaler
        )
    elif getattr(args, "init_from", None):
        from Halo_VLA.utils.warm_start_loader import WarmStartLoader

        WarmStartLoader.warm_start_optional(network, args.init_from, config=config)

    # Forward pass and all losses live in one module, so DDP sees every parameter that is used.
    if dual is not None:
        dual.set_training_step(global_step)
        step_module: nn.Module = DualSystemTrainingStep(dual)
    else:
        step_module = HaloVLATrainingStep(
            model,
            consistency=_build_consistency(args, config, device),
            action_loss_weight=args.action_loss_weight,
            visual_loss_weight=config.visual_loss_weight,
            perceptual_weight=args.perceptual_weight,
            ssim_weight=args.ssim_weight,
            temporal_weight=args.temporal_weight,
        )
    train_step = session.wrap(step_module, find_unused_parameters=True)  # batches may skip a head
    records = TrainingLogger(args, session.is_main)
    evaluator = VLAEvaluator(max_batches=args.eval_max_batches, flow_steps=args.eval_flow_steps)

    # 6. Training loop.
    model.train()
    saved_at = global_step  # optimizer steps at the last checkpoint (or at the start)
    epoch_viz = EpochVisualizer()
    stage_label = (
        "PRETRAIN"
        if args.dataset == "egocentric"
        else ("MIDTRAIN" if args.dataset == "simulation_bc" else getattr(args, "hf_stage", "train").upper())
    )
    if getattr(args, "vis_every_epoch", True) and getattr(args, "vis_rollout_task", True) and session.is_main and dual is None:
        epoch_viz.capture_baseline(
            model=model,
            tokenizer=tokenizer,
            device=device,
            model_name=getattr(config, "llm_backbone", None) or "HALE-WAM",
            amp_dtype=amp_dtype,
        )
    for epoch in range(start_epoch, args.epochs + 1):
        session.set_epoch(train_loader, epoch)  # new shuffle every epoch
        sums = dict.fromkeys(("lang", "act", "vis", "total"), 0.0)
        micro_steps = 0
        started = time.time()
        last_batch = None
        optimizer.zero_grad()

        for number, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            last_batch = batch
            if number == 1 and epoch == 1:
                records.first_sample(batch, tokenizer)

            # 6a. Forward and backward. Gradients are only synchronised on the updating micro-batch.
            update = number % accumulate == 0 or number == len(train_loader)
            sync = train_step.no_sync() if session.distributed and not update else nullcontext()
            with sync:
                with autocast(device.type, dtype=amp_dtype, enabled=amp):
                    out = train_step(batch)
                scaler.scale(out.total / accumulate).backward()  # so the sum is an average
            micro_steps += 1
            for name in sums:
                sums[name] += getattr(out, name).item()
            if not update:
                continue

            # 6b. Clip, update, advance the schedule.
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(trainable, args.grad_clip)
            if dual is not None:
                dual.mask_frozen_gradients()  # pre-alignment stage: System 1 does not move yet
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1
            if dual is not None:
                dual.set_training_step(global_step)

            # 6c. Records, and now and then a GIF of what the model predicts.
            records.step(epoch, number, len(train_loader), global_step, out,
                         optimizer.param_groups[0]["lr"], batch["images"])
            if args.vis_every > 0 and global_step % args.vis_every == 0 and session.is_main:
                generate_training_visualization(
                    model=model, batch=batch, tokenizer=tokenizer, device=device,
                    output_dir=checkpoints.directory, global_step=global_step, epoch=epoch,
                    max_videos=args.vis_max_videos, pace=args.vis_pace,
                    diffusion_steps=args.vis_diffusion_steps,
                )

        # 7. End of epoch: summary over all processes, per-epoch visualizations, validation and checkpoint.
        averages = {name: session.mean(total / max(micro_steps, 1)) for name, total in sums.items()}
        records.epoch(epoch, time.time() - started, micro_steps, global_step, averages)
        if getattr(args, "vis_every_epoch", True) and session.is_main:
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
            )
        epoch_metric = averages["total"]
        if val_loader is not None and epoch % args.eval_every == 0:
            if session.is_main:  # the unwrapped step, so it does not wait for the other processes
                val_metrics = evaluator.run(step_module, val_loader, device, amp=amp, amp_dtype=amp_dtype)
                records.validation(epoch, val_metrics)
                if isinstance(val_metrics, dict) and "total" in val_metrics:
                    epoch_metric = float(val_metrics["total"])
            session.barrier()
        # Checkpoints track best loss across every epoch (keeping halo_vla_best.pt when keep_last=1).
        due = args.save_every > 0 and global_step // args.save_every > saved_at // args.save_every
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
                write_epoch_ckpt=(due or epoch == args.epochs),
            )
        if due:
            saved_at = global_step

    logger.info("Training complete.")
    records.close()
    session.barrier()
    session.close()
