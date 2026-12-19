"""Command-line arguments of ``hale-wam-train`` (model, data, optimisation, distributed, YAML)."""

import argparse
import sys

from Halo_VLA.device import get_device
from Halo_VLA.dual_system import PRESETS as DUAL_PRESETS
from Halo_VLA.training.webdataset_cli import WebDatasetCliOptions


# CLI
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The CLI; with ``--config run.yaml`` the YAML supplies the defaults and flags still win."""
    p = argparse.ArgumentParser(description="Train Halo-VLA")
    p.add_argument("--config", default=None, metavar="YAML",
                   help="Hale-VLM-style run config (configs/*.yaml, `inherits:` supported); command-line "
                        "flags override its values")
    p.add_argument("--model_option", action="append", default=[], metavar="KEY=VALUE",
                   help="set any HaloVLMConfig field, e.g. emb_dim=256, use_moe=false (repeatable)")

    # Data
    p.add_argument(
        "--dataset",
        choices=("eo", "moma", "droid", "language", "hf_stream", "egocentric", "simulation_bc", "libero"),
        default="eo",
        help="eo: EO-Data1.5M; moma: local AIRoA MoMa clone; droid: lerobot/droid_100 clone; "
             "hf_stream: per-robot HF streaming datasets (aloha/g1/droid/libero*); "
             "libero: all LIBERO Hugging Face streaming suites (all/spatial/object/goal/10/pi); "
             "egocentric: streaming human egocentric hand video + 3D actions (arete-robotics/egocentric-10k-actions-sample); "
             "simulation_bc: MuJoCo ALOHA Behavior Cloning demonstrations; "
             "language: text in, the model dreams the next chunks as words and as text-on-white pictures",
    )
    p.add_argument("--hf_robot", default="aloha",
                   choices=("aloha", "g1", "droid", "libero", "libero_all", "libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_100", "libero_pi"),
                   help="Robot or LIBERO suite key for --dataset hf_stream.")
    p.add_argument("--hf_repo_id", default=None,
                   help="Optional custom HF dataset repo override for --dataset hf_stream, libero, or egocentric.")
    p.add_argument("--hf_stage", default="pretrain", choices=("pretrain", "midtrain", "finetune"),
                   help="Training stage split for --dataset hf_stream.")
    p.add_argument("--libero_suite", default="all",
                   choices=("all", "spatial", "object", "goal", "10", "100", "pi"),
                   help="LIBERO suite to stream when --dataset libero (default: all 40 tasks in HuggingFaceVLA/libero).")
    p.add_argument("--libero_wrist_camera", default=True, action=argparse.BooleanOptionalAction,
                   help="Include wrist camera frame alongside primary camera when available in LIBERO.")
    p.add_argument("--egocentric_config", default="default",
                   help="Dataset config/subset for --dataset egocentric (default: default).")
    p.add_argument("--prompt_template", default="auto",
                   help="Conversation prompt template (LLaMA-Factory style: auto, lfm3, chatml, qwen, "
                        "llama3, gemma, mistral, alpaca, vicuna, plain).")
    p.add_argument(
        "--sim_cameras",
        nargs="+",
        default=["overhead_cam"],
        help="MuJoCo cameras rendered for simulation_bc (e.g. overhead_cam wrist_cam_left wrist_cam_right)",
    )
    p.add_argument(
        "--sim_predict_cameras",
        nargs="+",
        default=None,
        help="Subset of sim_cameras predicted by the world model (default: all sim_cameras)",
    )
    p.add_argument(
        "--droid_data_root",
        default=None,
        help="Path to local lerobot/droid_100 clone. Required for --dataset droid.",
    )
    p.add_argument(
        "--droid_camera",
        default="observation.images.exterior_image_1_left",
        help="Which camera view to use for image frames: a key under videos/ (DROID, or a replayed sim dataset).",
    )
    p.add_argument("--droid_cameras", nargs="+", default=None,
                   help="several cameras in one sample (first = primary); --num_predict_frames counts every "
                        "camera's frames, and the world model must not predict rgb")
    p.add_argument("--droid_normalize", default=False, action=argparse.BooleanOptionalAction,
                   help="standardise actions and states per joint; statistics go to meta/joint_stats.json")
    p.add_argument("--droid_frame_cache_dir", default=None,
                   help="decode videos once into this folder instead of holding all frames in memory")
    p.add_argument("--droid_geometry_teacher", default="da3", choices=("da3", "moge2", "sim"),
                   help="Teacher that labels depth and normals: da3 (Apache-2.0), moge2 (non-commercial weights) or "
                        "sim (exact simulator depth from hale-wam-sim-replay).")
    p.add_argument("--droid_geometry_tile_scale", type=int, default=None,
                   help="Also label zoomed tiles at this scale (Depth-Pro style; about 15x slower).")
    p.add_argument("--consistency_enabled", default=True, action=argparse.BooleanOptionalAction,
                   help="depth-action consistency loss (docs/depth_action_consistency.md)")
    p.add_argument("--consistency_weight", type=float, default=1.0)
    p.add_argument("--consistency_warmup_steps", type=int, default=2000)
    p.add_argument("--consistency_ramp_steps", type=int, default=2000)
    p.add_argument("--consistency_detach_depth", default=True, action=argparse.BooleanOptionalAction)
    p.add_argument("--consistency_tolerance_cm", type=float, default=1.5)
    p.add_argument("--consistency_delta_cm", type=float, default=1.0)
    p.add_argument("--consistency_dynamic_threshold_cm", type=float, default=3.0)
    p.add_argument("--consistency_visibility_tolerance_cm", type=float, default=2.0)
    p.add_argument("--world_model_targets", nargs="+", default=["depth", "normal"],
                   choices=("rgb", "depth", "normal", "optical_flow"),
                   help="What the world model predicts. Any subset (e.g. depth optical_flow, omitting rgb/normal).")
    p.add_argument("--droid_geometry_cache_dir", default=None,
                   help="Label every video with depth and normals (--droid_geometry_teacher) into this folder before "
                        "training; needed when the world model predicts geometry.")
    p.add_argument("--droid_all_moments", default=False, action=argparse.BooleanOptionalAction,
                   help="also train on the first and last moments of each episode")
    p.add_argument(
        "--moma_data_root",
        default=None,
        help="Path to local airoa-moma clone (episodes.jsonl + videos/). Required for --dataset moma.",
    )
    p.add_argument("--language_dataset", default="roneneldan/TinyStories",
                   help="Hugging Face text dataset for --dataset language.")
    p.add_argument("--language_text_column", default="text", help="Column holding the text.")
    p.add_argument("--language_split", default="train", help="Split to read (train / validation).")
    p.add_argument("--language_streaming", action="store_true",
                   help="Stream the dataset instead of loading it; --max_samples is then the windows per epoch.")
    p.add_argument("--language_words_per_frame", type=int, default=8,
                   help="Words typed on one picture (--dataset language).")
    p.add_argument("--language_context_chunks", type=int, default=8,
                   help="Chunks of words the model reads as text (--dataset language); "
                        "--num_predict_frames chunks are dreamed.")
    p.add_argument("--moma_camera", default="head", choices=("hand", "head"))
    p.add_argument(
        "--moma_num_frames",
        type=int,
        default=5,
        help="Context frames per sample fed to the model as input",
    )
    p.add_argument(
        "--num_predict_frames",
        type=int,
        default=5,
        help="Future frames to predict beyond the context window (sets num_visual_predict_frames)",
    )
    p.add_argument("--moma_frame_stride", type=int, default=25)
    p.add_argument("--moma_max_action_len", type=int, default=256)
    p.add_argument(
        "--moma_num_workers",
        type=int,
        default=0,
        help="Video decoding is safest with 0 workers; increase if you use a thread-safe backend",
    )
    p.add_argument("--subset", default="interleave-temporal")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_seq_len", type=int, default=256)
    p.add_argument("--action_dim", type=int, default=32)
    p.add_argument("--state_dim", type=int, default=32)
    p.add_argument("--action_chunk_size", type=int, default=16)
    p.add_argument("--action_decoding", default="flow", choices=("flow", "tokens", "both"),
                   help="flow head, RT-2-style action tokens (needs hale-wam-action-tokens), or both")
    p.add_argument("--action_token_bins", type=int, default=256,
                   help="tokens per action value; must match meta/action_tokens.json")
    p.add_argument("--action_token_steps", type=int, default=None,
                   help="future steps written as tokens (default: --action_chunk_size)")
    p.add_argument(
        "--projector_type",
        default="mlp",
        choices=("mlp", "pixel_unshuffle", "qformer", "gated_cross_attention"),
        help="Vision -> decoder projector: per-patch MLP, Q-Former, or gated cross-attention.",
    )
    p.add_argument(
        "--num_query_tokens",
        type=int,
        default=None,
        help="Image tokens per image for qformer / gated_cross_attention (default: config value).",
    )
    p.add_argument("--max_samples", type=int, default=2000,
                    help="Limit dataset to N samples for fast loading (None = all)")

    # Training
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument(
        "--grad_accum_steps",
        type=int,
        default=1,
        help="Accumulate gradients over N micro-steps before each optimizer update. "
             "Effective batch = batch_size × grad_accum_steps.",
    )
    p.add_argument("--action_loss_weight", type=float, default=1.0)
    p.add_argument(
        "--visual_loss_weight",
        type=float,
        default=None,
        help="Weight for DiT frame/depth/flow loss (default: config.visual_loss_weight)",
    )
    p.add_argument(
        "--ssim_weight",
        type=float,
        default=0.4,
        help="Weight for SSIM loss inside vis loss (0 = disabled)",
    )
    p.add_argument(
        "--temporal_weight",
        type=float,
        default=0.0,
        help="weight of the loss that makes neighbouring frames' velocities similar; it compares "
             "independently noised velocities and lowered quality when measured, so it is off",
    )

    # Distributed training: DDP, one process per GPU
    p.add_argument("--nproc", type=int, default=0,
                   help="DDP processes: 0 = every visible CUDA GPU (1 on CPU / Apple GPU); ignored under torchrun")

    # Device
    p.add_argument("--seed", type=int, default=None,
                   help="seed torch before the model is built, so two runs start from the same weights and data order "
                        "(default: unseeded)")
    p.add_argument("--device", default="auto", type=get_device, help="auto | cpu | cuda | rocm (AMD) | mps (Apple); falls back if unavailable")
    p.add_argument(
        "--precision",
        choices=("auto", "fp32", "bf16", "fp16"),
        default="auto",
        help="mixed-precision autocast dtype; auto selects bf16 on Mac MPS & bf16-capable CUDA GPUs",
    )

    # Logging & checkpoints
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_every", type=int, default=100,
                   help="save at the end of the epoch in which another N optimizer steps passed (0 = only at the end)")
    p.add_argument("--keep_ckpts", type=int, default=3,
                    help="Keep only the last N checkpoints (0 = keep all)")
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument(
        "--resume",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to a checkpoint (.pt) to resume from. Restores model weights, "
             "optimizer, scheduler, scaler, and global_step. Training continues "
             "from the next epoch after the one stored in the checkpoint.",
    )
    p.add_argument(
        "--init_from",
        type=str,
        default=None,
        metavar="PATH",
        help="Warm-start model weights from an earlier stage checkpoint (strict=False, fresh optimizer).",
    )
    p.add_argument(
        "--tensorboard_dir",
        type=str,
        default="runs",
        help="TensorBoard root; logs go under runs/<timestamp>/ unless --tb_run_name is set. Empty string disables.",
    )
    p.add_argument(
        "--tb_run_name",
        type=str,
        default="",
        help="Subfolder under tensorboard_dir (default: timestamp)",
    )
    p.add_argument(
        "--tb_image_every",
        type=int,
        default=10,
        help="Log input frame strip every N steps (0 = off; increases log size)",
    )
    p.add_argument(
        "--tb_tpv_diagnostics",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Log heavy per-epoch encoder attention maps & TPV-only diagnostics to TensorBoard",
    )
    p.add_argument(
        "--sim_task",
        default="transfer",
        choices=("transfer", "hurdle_transfer", "multi_task"),
        help="MuJoCo simulation BC task for midtraining",
    )
    p.add_argument(
        "--sim_num_tasks",
        type=int,
        default=50,
        help="Number of tasks (1..100) sampled from SimTaskSuite when --sim_task multi_task",
    )

    # Visualisation during training
    p.add_argument("--vis_every", type=int, default=10,
                    help="Generate vis videos every N steps (0 = disabled)")
    p.add_argument("--vis_every_epoch", default=True, action=argparse.BooleanOptionalAction,
                   help="Generate quadrant.gif, rollout_model_view.gif, rollout_task.gif at every epoch end")
    p.add_argument("--vis_after_training", default=False, action=argparse.BooleanOptionalAction,
                   help="Generate all visualizations once after training completes (when vis_every_epoch is off)")
    p.add_argument("--vis_quadrant", default=True, action=argparse.BooleanOptionalAction)
    p.add_argument("--vis_rollout_model_view", default=True, action=argparse.BooleanOptionalAction)
    p.add_argument("--vis_rollout_task", default=True, action=argparse.BooleanOptionalAction)
    p.add_argument("--vis_generate_text", default=True, action=argparse.BooleanOptionalAction,
                   help="Let the model write its caption ('predicted answer') in the GIFs. Each token re-runs the "
                        "full forward pass without a KV cache (seconds per token on MPS), so disable for fast training.")
    p.add_argument("--vis_diffusion_steps", type=int, default=None,
                   help="MeanFlow steps in the training GIFs (default: dit_num_sample_steps); more = smoother GIF")
    p.add_argument("--vis_max_videos", type=int, default=4,
                    help="Max videos per visualisation round")
    p.add_argument("--vis_pace", type=float, default=1.0, help="training GIF speed; above 1 is slower")

    # Vision encoder (mirrors Hale-VLM's vision.encoder)
    vis = p.add_argument_group("Vision encoder")
    vis.add_argument("--vision_encoder", default="vit",
                     help="vit: built-in ViT; siglip/clip: pretrained Hub tower; any name registered "
                          "in models/vision_encoders/vision_encoder_registry.py")
    vis.add_argument("--vision_model_id", default=None, help="siglip/clip repo (default: *-base-patch16-224)")
    vis.add_argument("--vision_freeze", default=None, action=argparse.BooleanOptionalAction,
                     help="freeze the encoder (default: frozen for pretrained encoders, trained for vit)")

    # Validation (mirrors Hale-VLM's evaluator): held-out losses + action metrics
    val = p.add_argument_group("Validation")
    val.add_argument("--val_fraction", type=float, default=0.0,
                     help="hold out this share of the training samples for validation (0 = off)")
    val.add_argument("--val_seed", type=int, default=0, help="seed of the held-out permutation")
    val.add_argument("--eval_every", type=int, default=1, help="validate every N epochs")
    val.add_argument("--eval_max_batches", type=int, default=None, help="cap validation batches")
    val.add_argument("--eval_flow_steps", type=int, default=None, help="Euler steps for action sampling")

    # Dual-system VLA (src/Halo_VLA/dual_system, docs/dual_system.md)
    ds = p.add_argument_group("Dual-system VLA")
    ds.add_argument("--dual_system", default="none", choices=("none", "custom", *sorted(DUAL_PRESETS)),
                    help="none: single-system Halo-VLA; a preset / custom: HaloVLM becomes System 2 of a "
                         "slow/fast dual system")
    ds.add_argument("--dual_system_option", action="append", default=[], metavar="KEY=VALUE",
                    help="override a dual-system setting, e.g. latent=pooled, policy=diffusion, async_steps=4 "
                         "(repeatable)")

    # Language backbone (optional; needs HaleBlocks' finetune extra: transformers + peft)
    llm = p.add_argument_group("LLM backbone (optional, replaces the built-in decoder)")
    llm.add_argument("--llm_backbone", default=None,
                     help="registered fine-tunable LLM (hale_core.nn.llm.list_llm_backbones()), e.g. "
                          "smollm2-360m, qwen3-1.7b, smollm3-3b, qwen3.5-4b-base, gemma4-e4b, ministral3-3b, "
                          "cosmos-reason2-2b, lfm2.5-vl-1.6b, hale-autoregressive")
    llm.add_argument("--llm_model_id", default=None, help="override the registered Hub repo / local path")
    llm.add_argument("--llm_checkpoint", default=None, help="HaloDiffusionLLM .pt for hale-* backbones")
    llm.add_argument("--llm_finetune", default="lora", choices=("lora", "full", "frozen"))
    llm.add_argument("--llm_lora_r", type=int, default=16)
    llm.add_argument("--llm_lora_alpha", type=int, default=32)
    llm.add_argument("--llm_lora_dropout", type=float, default=0.05)
    llm.add_argument("--llm_lora_target", default=None,
                     help="LoRA target modules (LLaMA-Factory style: 'all', 'attention', 'mlp', "
                          "'default', or comma-separated names like 'q_proj,v_proj')")
    llm.add_argument("--llm_freeze_embeddings", action="store_true",
                     help="keep token embeddings / LM head frozen (default: trained, so the VLA's new "
                          "special tokens are learned)")
    llm.add_argument("--llm_dtype", default="bfloat16", choices=("float32", "float16", "bfloat16"))
    llm.add_argument("--llm_gradient_checkpointing", action="store_true")
    llm.add_argument("--llm_attn_implementation", default="sdpa",
                     help="sdpa / eager / flash_attention_2 (Gemma: eager)")

    # Optional data format (needs HaleBlocks' webdataset extra)
    WebDatasetCliOptions.add_arguments(p)

    known, _ = p.parse_known_args(argv)
    if known.config:
        from Halo_VLA.config.run_config import (
            load_vla_config,  # lazy: needs HaleBlocks (pydantic schemas)
        )

        run = load_vla_config(known.config)
        p.set_defaults(**run.train_arguments(), model_overrides=run.model_overrides(), run_variant=run.variant)
    args = p.parse_args(argv)
    args.argv = list(sys.argv[1:] if argv is None else argv)  # recorded next to the checkpoints
    return args
