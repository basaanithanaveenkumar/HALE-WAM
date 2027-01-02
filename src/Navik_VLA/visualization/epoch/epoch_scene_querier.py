"""Model scene querying, frame normalization, and ALOHA state encoding for epoch visuals."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from Navik_VLA.data.datasets.embodiment_slots import EmbodimentSlots
from Navik_VLA.nn.models.visual_prediction.observed_frame import last_observed_frame
from Navik_VLA.visualization.showcase.frame_sampler import sample_frames_and_depth
from Navik_VLA.visualization.showcase.image_conversion import to_rgb
from Navik_VLA.visualization.text_generation import generate_text


class EpochSceneQuerier:
    """Runs Navik-VLA inference on a MuJoCo or dataset frame window."""

    @staticmethod
    def normalise_mujoco_frames(frames: list[np.ndarray], model, device: torch.device) -> torch.Tensor:
        """Convert MuJoCo RGB frames ``list[[H, W, 3]]`` to normalised ``[1, T, 3, S, S]`` tensor."""
        cfg = getattr(model, "config", None)
        img_size = int(getattr(cfg, "img_size", 224))
        mean = torch.tensor(getattr(cfg, "img_mean", (0.485, 0.456, 0.406)), device=device).view(1, 1, 3, 1, 1)
        std = torch.tensor(getattr(cfg, "img_std", (0.229, 0.224, 0.225)), device=device).view(1, 1, 3, 1, 1)
        arr = torch.from_numpy(np.stack(frames, axis=0)).to(device=device, dtype=torch.float32) / 255.0
        arr = arr.permute(0, 3, 1, 2)  # [T, 3, H, W]
        if arr.shape[-2:] != (img_size, img_size):
            arr = F.interpolate(arr, size=(img_size, img_size), mode="bilinear", align_corners=False)
        return (arr.unsqueeze(0) - mean) / std  # [1, T, 3, S, S]

    @staticmethod
    def encode_aloha_state(
        raw_state: np.ndarray | list[np.ndarray],
        model,
        device: torch.device,
        *,
        embodiment: str = "aloha",
    ) -> torch.Tensor:
        """Pack one or more MuJoCo states into ``[1, K, state_dim]`` using ``EmbodimentSlots``."""
        state_dim = int(getattr(getattr(model, "config", None), "state_dim", 14))
        if isinstance(raw_state, (list, tuple)):
            seq = [np.asarray(s, dtype=np.float32) for s in raw_state]
        else:
            arr = np.asarray(raw_state, dtype=np.float32)
            seq = [arr] if arr.ndim == 1 else list(arr)
        if not seq:
            return torch.zeros((1, 1, state_dim), device=device, dtype=torch.float32)
        if embodiment == "aloha" and seq[0].size in (16, 33):
            embodiment = "bimanual_panda"
            seq = [s[:16] if s.size == 33 else s for s in seq]
        encoded = np.stack([EmbodimentSlots.pack(s, embodiment, state_dim) for s in seq], axis=0)
        return torch.from_numpy(encoded).to(device=device, dtype=torch.float32).unsqueeze(0)  # [1, K, state_dim]

    @classmethod
    def query(
        cls,
        model,
        tokenizer,
        scene_frames: list[np.ndarray],
        raw_state: np.ndarray | list[np.ndarray],
        instruction: str,
        device: torch.device,
        *,
        num_sample_frames: int = 3,
        max_new_tokens: int = 16,
        do_generate_text: bool = True,
        amp_dtype: torch.dtype | None = None,
        cameras: tuple[str, ...] | None = None,
        frames_per_camera: int | None = None,
        action_dim_mask: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[list[np.ndarray] | None, list[np.ndarray] | None, str | None, np.ndarray | None]:
        """Run ``model`` on scene frames for future RGB, future depth, language, and actions."""
        if model is None or tokenizer is None or not scene_frames:
            return None, None, None, None
        was_training = model.training
        model.eval()
        imagined, imagined_depth, reply, chunk = None, None, None, None
        try:
            n_hist = max(1, int(frames_per_camera or num_sample_frames))
            if cameras is not None and len(cameras) > 1:
                ctx_frames = list(scene_frames)
            else:
                ctx_frames = list(scene_frames)[-n_hist:]
                while len(ctx_frames) < n_hist:
                    ctx_frames = [ctx_frames[0], *ctx_frames]
            images = cls.normalise_mujoco_frames(ctx_frames, model, device)
            im_mask = torch.ones((1, images.size(1)), device=device, dtype=torch.long)
            if isinstance(raw_state, (list, tuple)):
                ctx_states = list(raw_state)[-n_hist:]
                while ctx_states and len(ctx_states) < n_hist:
                    ctx_states = [ctx_states[0], *ctx_states]
            else:
                ctx_states = [raw_state]
            st = cls.encode_aloha_state(ctx_states, model, device)

            from Navik_VLA.core.prompts import get_prompt_template

            cfg = getattr(model, "config", None)
            img_tok = getattr(cfg, "image_token", "<image>")
            st_tok = getattr(cfg, "state_token", "<state>")
            wv_tok = getattr(cfg, "world_video_token", "<halo_world_video>")
            act_tok = getattr(cfg, "action_token", "<halo_action>")
            n_pred_wv = int(getattr(cfg, "num_visual_predict_frames", 0))
            wv_per_frame = max(1, int(getattr(cfg, "num_world_tokens_per_frame", 1)))
            n_act_q = max(1, int(getattr(cfg, "num_action_query_tokens", 1)))
            wv_tags = wv_tok * max(0, n_pred_wv * wv_per_frame)
            act_tags = act_tok * n_act_q
            tpl = get_prompt_template(
                getattr(cfg, "prompt_template", "auto"),
                llm_backbone=getattr(cfg, "llm_backbone", None),
            )
            if cameras is not None and len(cameras) > 1 and hasattr(tpl, "format_camera_tokens"):
                img_tags = tpl.format_camera_tokens(cameras, n_hist, img_tok)
            else:
                img_tags = " ".join([img_tok] * images.size(1))
            st_tags = " ".join([st_tok] * st.size(1))
            is_sim_bc = bool(
                getattr(cfg, "ego_motion_enabled", False)
                or getattr(cfg, "depth_action_consistency_enabled", False)
            )
            user_suffix = (
                "Predict the future geometry, camera motion, visual rollout, and next action."
                if is_sim_bc
                else "Predict the robot motion and describe the next action."
            )
            system_prompt = getattr(
                cfg,
                "system_prompt",
                "You are a robotic VLA assistant. Given images and states, describe observations or predict the action trajectory.",
            )
            user_body = f"{img_tags} {st_tags} Task: {instruction}\n{user_suffix}"

            if do_generate_text:
                text_prompt = tpl.build_generation_prompt(
                    system_prompt=system_prompt, user_body=user_body, assistant_prefix_tokens=""
                )
                enc_txt = tokenizer(text_prompt, return_tensors="pt", add_special_tokens=False).to(device)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    text_out, _ = generate_text(
                        model, tokenizer, images, enc_txt["input_ids"], enc_txt["attention_mask"], st,
                        max_new_tokens=max_new_tokens, device=device,
                    )
                if text_out:
                    reply = text_out

            if is_sim_bc:
                plan_prefix = (
                    reply.splitlines()[0].strip()
                    if (reply and reply.strip().startswith("Step plan:"))
                    else "Step plan: Execute bimanual trajectory."
                )
                assistant_prefix = f"{plan_prefix}\n{wv_tags}{act_tags}"
            else:
                assistant_prefix = f"{wv_tags}{act_tags}"
            prompt_text = tpl.build_generation_prompt(
                system_prompt=system_prompt, user_body=user_body, assistant_prefix_tokens=assistant_prefix
            )
            enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
            with torch.no_grad(), torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                _, act_h, ctx, queries = model(
                    images=images, input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                    states=st, image_mask=im_mask,
                )
                vp = getattr(model, "meanflow_visual_predictor", None)
                if vp is not None and ctx is not None:
                    rgb_fut, depth_fut = sample_frames_and_depth(
                        vp, ctx, last_observed_frame(images, im_mask),
                        num_frames=model.config.num_visual_predict_frames,
                        queries=queries, action_hiddens=act_h,
                    )
                    imagined = [to_rgb(f) for f in rgb_fut[0]]
                    if depth_fut is not None:
                        imagined_depth = [to_rgb(f) for f in depth_fut[0]]
                elif vp is not None and vp.targets.has_depth and hasattr(model, "predict_n_depth_futures"):
                    depth_out = model.predict_n_depth_futures(
                        images, visual_context_emb=ctx, num_frames=model.config.num_visual_predict_frames,
                        world_video_query_hiddens=queries, image_mask=im_mask, action_hiddens=act_h,
                    )
                    if "depth" in depth_out:
                        imagined_depth = [to_rgb(f) for f in depth_out["depth"][0, 0]]
                        imagined = imagined_depth
                if act_h is not None and hasattr(model, "sample_actions"):
                    if action_dim_mask is not None:
                        raw_m = (
                            action_dim_mask.detach().to(device=device, dtype=torch.float32)
                            if torch.is_tensor(action_dim_mask)
                            else torch.as_tensor(action_dim_mask, device=device, dtype=torch.float32)
                        ).flatten()
                        target_dim = int(model.action_dim)
                        if raw_m.numel() < target_dim:
                            raw_m = torch.cat([raw_m, torch.zeros(target_dim - raw_m.numel(), device=device, dtype=torch.float32)], dim=0)
                        raw_m = raw_m[:target_dim]
                        act_mask_t = raw_m
                    else:
                        emb_name = "bimanual_panda" if (cameras and "head" in cameras) else "aloha"
                        act_mask_t = EmbodimentSlots.mask(emb_name, int(model.action_dim)).to(device)
                    pred = model.sample_actions(act_h, action_dim_mask=act_mask_t)
                    if pred is not None:
                        chunk = pred[0, 0].float().cpu().numpy()
        except Exception:
            logger.exception("model scene query failed; skipping future frames for this step")
        finally:
            model.train(was_training)
        return imagined, imagined_depth, reply, chunk
