"""Optional loader for NavikVLM + post-RL FlowActor weights during RL rollout visualization."""

from __future__ import annotations

from pathlib import Path

import torch
from loguru import logger


class EpochRlVisLoader:
    """Loads the stage's ``NavikVLM`` checkpoint (and FlowActor delta) for visualization."""

    @staticmethod
    def load(
        out_path: Path,
        config,
        instruction: str,
        state_dim: int,
        device: torch.device,
    ):
        """Return ``(vis_model, tokenizer, amp_dtype)`` or ``(None, None, None)``."""
        trunk_cfg = getattr(config, "trunk", None)
        if trunk_cfg is None:
            return None, None, None
        vla_cfg_path = getattr(trunk_cfg, "vla_config", None)
        if vla_cfg_path and Path(str(vla_cfg_path)).is_file():
            ckpt_candidate = out_path / "navik_vla_best.pt"
            if not ckpt_candidate.is_file() and getattr(config, "init_from", None):
                ckpt_candidate = Path(str(config.init_from))
            if not ckpt_candidate.is_file():
                return None, None, None
            from Navik_VLA.nn.models.navik_vla import NavikVLM
            from Navik_VLA.training.checkpoint_loader import CheckpointLoader
            from Navik_VLA.training.model_factory import ModelFactory
            from Navik_VLA.training.train_arg_parser import parse_args
            from Navik_VLA.training.warm_start_loader import WarmStartLoader

            args = parse_args(["--config", str(vla_cfg_path)])
            model_cfg = ModelFactory(args).config()
            model_cfg.gradient_checkpointing = False
            if getattr(trunk_cfg, "llm_lora_r", None) is not None:
                model_cfg.llm_lora_r = int(trunk_cfg.llm_lora_r)
            if getattr(trunk_cfg, "llm_lora_alpha", None) is not None:
                model_cfg.llm_lora_alpha = int(trunk_cfg.llm_lora_alpha)
            vis_model = NavikVLM(model_cfg)
            WarmStartLoader.warm_start_optional(vis_model, ckpt_candidate, config=model_cfg)
            init_ckpt = getattr(config, "init_from", None)
            if init_ckpt and Path(str(init_ckpt)).is_file() and Path(str(init_ckpt)).resolve() != ckpt_candidate.resolve():
                ckpt_payload = CheckpointLoader.load(str(ckpt_candidate), map_location="cpu")
                ckpt_sd = ckpt_payload.get("model_state_dict", {}) if isinstance(ckpt_payload, dict) else {}
                if not any(k.startswith("meanflow_visual_predictor.") for k in ckpt_sd):
                    init_payload = CheckpointLoader.load(str(init_ckpt), map_location="cpu")
                    init_sd = init_payload.get("model_state_dict", init_payload) if isinstance(init_payload, dict) else {}
                    wm_sd = {
                        k: v
                        for k, v in init_sd.items()
                        if k.startswith(("meanflow_visual_predictor.", "visual_predictor.", "world_video"))
                    }
                    if wm_sd:
                        vis_model.load_state_dict(wm_sd, strict=False)
                        logger.info("Loaded {} fallback world-model tensors from {}", len(wm_sd), init_ckpt)

            algo = getattr(config, "algorithm", "ppo")
            rl_ckpt = getattr(getattr(config, algo, None), "checkpoint", None)
            if rl_ckpt and Path(str(rl_ckpt)).is_file():
                payload = CheckpointLoader.load(str(rl_ckpt), map_location="cpu")
                actor_sd = payload.get("actor") if isinstance(payload, dict) else None
                if isinstance(actor_sd, dict):
                    fd_sd = {k[len("flow_decoder.") :]: v for k, v in actor_sd.items() if k.startswith("flow_decoder.")}
                    if fd_sd and hasattr(vis_model, "flow_matching_action_decoder"):
                        vis_model.flow_matching_action_decoder.load_state_dict(fd_sd, strict=False)

            tok = getattr(getattr(vis_model, "language", None), "tokenizer", None) or getattr(getattr(vis_model, "vlm", None), "tokenizer", None)
            amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None
            return vis_model.to(device).eval(), tok, amp_dtype

        tok_name = getattr(trunk_cfg, "tokenizer", None)
        if not tok_name:
            return None, None, None
        from Navik_VLA.rl.policy.hale_trunk import HaleTrunk
        from Navik_VLA.training.warm_start_loader import WarmStartLoader

        trunk = HaleTrunk(trunk_cfg, state_dim, instruction=instruction)
        ckpt_candidate = out_path / "navik_vla_best.pt"
        if ckpt_candidate.is_file():
            WarmStartLoader.warm_start_optional(trunk.vlm, ckpt_candidate, config=trunk.model_config)
        tok = getattr(getattr(trunk.vlm, "language", None), "tokenizer", None)
        return trunk.vlm.to(device).eval(), tok, None
