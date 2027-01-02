"""CLI argument group registrar for optimizer, device, logging, checkpoint, and visualization flags."""

from __future__ import annotations

import argparse

from Navik_VLA.core.device import get_device


class TrainingArgGroup:
    """Registers training loop, optimization, logging, checkpoint, and visualization CLI flags."""

    @staticmethod
    def register(p: argparse.ArgumentParser) -> None:
        """Attach training-loop arguments matching ``hale-wam-train`` defaults."""
        p.add_argument("--epochs", type=int, default=5)
        p.add_argument("--lr", type=float, default=1e-4)
        p.add_argument("--finetune_lr", type=float, default=None,
                       help="Separate lower learning rate for LoRA finetuning parameters (default: same as --lr).")
        p.add_argument("--weight_decay", type=float, default=0.01)
        p.add_argument("--optimizer", choices=("muon", "adamw", "adam", "sgd"), default="muon",
                       help="Optimizer choice (default: muon with auxiliary AdamW for non-2D/embedding params).")
        p.add_argument("--muon_momentum", type=float, default=0.95, help="Momentum for Muon/SGD.")
        p.add_argument("--muon_nesterov", default=True, action=argparse.BooleanOptionalAction,
                       help="Use Nesterov momentum for Muon/SGD.")
        p.add_argument("--muon_ns_steps", type=int, default=5,
                       help="Newton-Schulz orthogonalization steps in Muon.")
        p.add_argument("--muon_eps", type=float, default=1e-7, help="Numerical epsilon in Muon.")
        p.add_argument("--muon_adjust_lr_fn", choices=("original", "match_rms_adamw", "spectral_unclamped"),
                       default="match_rms_adamw", help="LR adjustment rule in Muon (default: match_rms_adamw).")
        p.add_argument("--adam_beta1", type=float, default=0.9, help="Adam/AdamW beta1 (also aux AdamW in Muon).")
        p.add_argument("--adam_beta2", type=float, default=0.95, help="Adam/AdamW beta2 (also aux AdamW in Muon).")
        p.add_argument("--adam_eps", type=float, default=1e-8, help="Adam/AdamW epsilon (also aux AdamW in Muon).")
        p.add_argument("--muon_aux_fused", default=True, action=argparse.BooleanOptionalAction,
                       help="Use fused CUDA AdamW for Muon auxiliary params (lower peak VRAM).")
        p.add_argument("--muon_aux_foreach", default=False, action=argparse.BooleanOptionalAction,
                       help="Use foreach AdamW for Muon auxiliary params (disable to avoid multi-tensor peak spikes).")
        p.add_argument("--muon_grokfast_enabled", default=False, action=argparse.BooleanOptionalAction,
                       help="Enable Grokfast-EMA slow-gradient amplification inside MuonWithAuxAdamW.")
        p.add_argument("--muon_grokfast_alpha", type=float, default=0.98,
                       help="Grokfast-EMA smoothing momentum alpha (typical: 0.98).")
        p.add_argument("--muon_grokfast_lamb", type=float, default=2.0,
                       help="Grokfast-EMA slow-gradient amplification factor lambda (typical: 2.0).")
        p.add_argument("--grad_clip", type=float, default=1.0)
        p.add_argument("--ema_decay", type=float, default=0.999)
        p.add_argument("--grad_accum_steps", type=int, default=1,
                       help="Accumulate gradients over N micro-steps before each optimizer update. "
                            "Effective batch = batch_size × grad_accum_steps.")
        p.add_argument("--action_loss_weight", type=float, default=1.0)
        p.add_argument("--visual_loss_weight", type=float, default=None,
                       help="Weight for DiT frame/depth/flow loss (default: config.visual_loss_weight)")
        p.add_argument("--ssim_weight", type=float, default=0.4,
                       help="Weight for SSIM loss inside vis loss (0 = disabled)")
        p.add_argument("--temporal_weight", type=float, default=0.0,
                       help="weight of the loss that makes neighbouring frames' velocities similar; it compares "
                            "independently noised velocities and lowered quality when measured, so it is off")
        p.add_argument("--nproc", type=int, default=0,
                       help="DDP processes: 0 = every visible CUDA GPU (1 on CPU / Apple GPU); ignored under torchrun")
        p.add_argument("--seed", type=int, default=None,
                       help="seed torch before the model is built, so two runs start from the same weights and data order "
                            "(default: unseeded)")
        p.add_argument("--device", default="auto", type=get_device,
                       help="auto | cpu | cuda | rocm (AMD) | mps (Apple); falls back if unavailable")
        p.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"), default="auto",
                       help="mixed-precision autocast dtype; auto selects bf16 on Mac MPS & bf16-capable CUDA GPUs")
        p.add_argument("--log_every", type=int, default=10)
        p.add_argument("--save_every", type=int, default=100,
                       help="save at the end of the epoch in which another N optimizer steps passed (0 = only at the end)")
        p.add_argument("--keep_ckpts", type=int, default=3,
                       help="Keep only the last N checkpoints (0 = keep all)")
        p.add_argument("--ckpt_dir", default="checkpoints")
        p.add_argument("--resume", type=str, default=None, metavar="PATH",
                       help="Path to a checkpoint (.pt) to resume from. Restores model weights, "
                            "optimizer, scheduler, scaler, and global_step. Training continues "
                            "from the next epoch after the one stored in the checkpoint.")
        p.add_argument("--init_from", type=str, default=None, metavar="PATH",
                       help="Warm-start model weights from an earlier stage checkpoint (strict=False, fresh optimizer).")
        p.add_argument("--tensorboard_dir", type=str, default="runs",
                       help="TensorBoard root; logs go under runs/<timestamp>/ unless --tb_run_name is set. Empty string disables.")
        p.add_argument("--tb_run_name", type=str, default="",
                       help="Subfolder under tensorboard_dir (default: timestamp)")
        p.add_argument("--tb_image_every", type=int, default=10,
                       help="Log input frame strip every N steps (0 = off; increases log size)")
        p.add_argument("--tb_tpv_diagnostics", default=False, action=argparse.BooleanOptionalAction,
                       help="Log heavy per-epoch encoder attention maps & TPV-only diagnostics to TensorBoard")
        p.add_argument("--gpu_monitor", default=False, action=argparse.BooleanOptionalAction,
                       help="Sample NVML GPU compute utilization per pipeline phase and print gap table at end of run")
        p.add_argument("--gpu_gap_threshold", type=float, default=20.0,
                       help="GPU utilization percent threshold below which a sample counts as an idle/gap")
        p.add_argument("--sim_task", default="transfer", choices=("transfer", "hurdle_transfer", "multi_task"),
                       help="MuJoCo simulation BC task for midtraining")
        p.add_argument("--sim_num_tasks", type=int, default=50,
                       help="Number of tasks (1..100) sampled from SimTaskSuite when --sim_task multi_task")
        p.add_argument("--vis_every", type=int, default=10,
                       help="Generate vis videos every N steps (0 = disabled)")
        p.add_argument("--vis_every_epoch", default=True, action=argparse.BooleanOptionalAction,
                       help="Generate quadrant.gif, rollout_model_view.gif, rollout_task.gif at every epoch end")
        p.add_argument("--vis_after_training", default=False, action=argparse.BooleanOptionalAction,
                       help="Generate all visualizations once after training completes (when vis_every_epoch is off)")
        p.add_argument("--vis_quadrant", default=True, action=argparse.BooleanOptionalAction)
        p.add_argument("--vis_rollout_model_view", default=True, action=argparse.BooleanOptionalAction)
        p.add_argument("--vis_world_model_action", default=True, action=argparse.BooleanOptionalAction)
        p.add_argument("--vis_rollout_task", default=True, action=argparse.BooleanOptionalAction)
        p.add_argument("--vis_attention_rollout", default=True, action=argparse.BooleanOptionalAction)
        p.add_argument("--vis_generate_text", default=True, action=argparse.BooleanOptionalAction,
                       help="Let the model write its caption ('predicted answer') in the GIFs. Each token re-runs the "
                            "full forward pass without a KV cache (seconds per token on MPS), so disable for fast training.")
        p.add_argument("--vis_diffusion_steps", type=int, default=None,
                       help="MeanFlow steps in the training GIFs (default: dit_num_sample_steps); more = smoother GIF")
        p.add_argument("--vis_max_videos", type=int, default=4,
                       help="Max videos per visualisation round")
        p.add_argument("--vis_pace", type=float, default=1.0, help="training GIF speed; above 1 is slower")
        p.add_argument("--vis_gripper_init_offset", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                       help="Initial [dx, dy, dz] m gripper perturbation (±dx, dy, dz) for rollout comparison GIFs")
