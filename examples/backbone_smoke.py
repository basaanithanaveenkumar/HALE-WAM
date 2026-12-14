"""Dry-run & smoke test for LFM3 / Omni / Vision + Lifting configs.

Usage:
    python examples/backbone_smoke.py --config configs/examples/lfm3_siglip_lift.yaml
"""

from __future__ import annotations

import argparse
import time

import torch

from Halo_VLA.config import HaloVLMConfig
from Halo_VLA.config.overrides import apply_model_overrides
from Halo_VLA.config.run_config import load_vla_config
from Halo_VLA.config.tokens import get_token
from Halo_VLA.models.halo_vla import HaloVLM
from Halo_VLA.training.training_step.halo_vla_training_step import HaloVLATrainingStep


def run_smoke(config_path: str, device_str: str | None = None, dtype: str | None = None) -> dict:
    run = load_vla_config(config_path)
    args = run.train_arguments()
    overrides = run.model_overrides()

    cfg = HaloVLMConfig(
        action_dim=args.get("action_dim", 14),
        state_dim=args.get("state_dim", 14),
        action_chunk_size=args.get("action_chunk_size", 16),
        num_visual_predict_frames=args.get("num_predict_frames", 5),
        proj_type=args.get("projector_type", "mlp"),
        world_model_targets=tuple(args.get("world_model_targets", ["rgb"])),
        vision_encoder=args.get("vision_encoder", "vit"),
        vision_model_id=args.get("vision_model_id"),
        vision_freeze=args.get("vision_freeze"),
        llm_backbone=args.get("llm_backbone"),
        llm_model_id=args.get("llm_model_id"),
        llm_finetune=args.get("llm_finetune", "lora"),
        llm_dtype=dtype or args.get("llm_dtype", "float32"),
    )
    apply_model_overrides(cfg, overrides)
    if dtype is not None:
        cfg.llm_dtype = dtype

    if device_str is None:
        device_str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(device_str)
    if device.type == "mps" and cfg.llm_dtype == "bfloat16":
        cfg.llm_dtype = "float16"

    t0 = time.time()
    model = HaloVLM(cfg).to(device)
    step_mod = HaloVLATrainingStep(model, action_loss_weight=1.0, visual_loss_weight=1.0)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    tok = model.language.tokenizer if model.language is not None else None
    prompt = (
        f"{get_token('image_token')} {get_token('state_token')} Task: lift bar\n"
        f"{get_token('world_video_token') * cfg.num_visual_predict_frames}{get_token('action_token')}"
    )
    if tok is not None:
        enc = tok(prompt, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
    else:
        input_ids = torch.tensor(
            [[cfg.image_token_id, cfg.state_token_id, 10, 11] + [cfg.world_video_token_id] * cfg.num_visual_predict_frames + [cfg.action_token_id]],
            device=device,
        )
        attention_mask = torch.ones_like(input_ids)

    labels = input_ids.clone()
    batch = {
        "images": torch.randn(1, 1, 3, cfg.img_size, cfg.img_size, device=device),
        "future_frames": torch.randn(1, cfg.num_visual_predict_frames, 3, cfg.img_size, cfg.img_size, device=device),
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "actions": torch.randn(1, cfg.action_chunk_size, cfg.action_dim, device=device),
        "action_mask": torch.ones(1, cfg.action_chunk_size, dtype=torch.long, device=device),
        "states": torch.randn(1, 1, cfg.state_dim, device=device),
    }

    out = step_mod(batch)
    out.total.backward()
    elapsed = time.time() - t0

    lift_metrics = {k: round(float(v), 4) for k, v in model.last_lifting_metrics.items()}
    summary = {
        "config": config_path,
        "device": device_str,
        "dtype": cfg.llm_dtype,
        "vision_encoder": cfg.vision_encoder,
        "llm_backbone": cfg.llm_backbone,
        "lifting_type": cfg.lifting_type,
        "vision_num_tokens": cfg.vision_num_tokens,
        "trainable_M": round(trainable / 1e6, 2),
        "total_M": round(total / 1e6, 2),
        "loss_total": round(float(out.total), 4),
        "loss_lang": round(float(out.lang), 4),
        "loss_act": round(float(out.act), 4),
        "loss_vis": round(float(out.vis), 4),
        "lifting_metrics": lift_metrics,
        "elapsed_s": round(elapsed, 2),
    }
    print(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    args = parser.parse_args()
    run_smoke(args.config, device_str=args.device, dtype=args.dtype)


if __name__ == "__main__":
    main()
