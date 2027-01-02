"""Multi-view post-training video visualizer for Vision, DINO-head, and LLM action->image attention."""

from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from PIL import Image, ImageDraw

from Navik_VLA.nn.models.vision_encoders import encode_spatial_features
from Navik_VLA.visualization.encoder_attention_visualizer import EncoderAttentionVisualizer
from Navik_VLA.visualization.text_generation import generate_text


class AttentionRolloutVideo:
    """Renders an animated multi-view attention video after training completes.

    Each frame displays:
    - A top banner with ``Stage | Dataset | Frame t/T``, decoded language **Prompt**, and
      generated **Reasoning / Answer**.
    - One **2 rows × 3 columns** grid per camera view:
      Row 1: ``[Raw RGB | Vision Mean Attn | DINO Head 1]``
      Row 2: ``[DINO Head 2 | DINO Head 3 | LLM <action>->Img]``.
    """

    NUM_COLS = 3
    NUM_ROWS = 2
    NUM_PANELS = 6
    BANNER_H = 74
    COL_HEADER_H = 24
    ROW_TITLES: tuple[tuple[str, ...], ...] = (
        ("Raw RGB", "Vision Mean Attn", "VLM Head 1 (DINO-style)"),
        ("VLM Head 2 (DINO-style)", "VLM Head 3 (DINO-style)", "LLM <action> -> Img"),
    )

    def __init__(
        self,
        *,
        fps: int = 8,
        max_new_tokens: int = 24,
        blend_alpha: float = 0.6,
    ) -> None:
        self.fps = max(1, int(fps))
        self.max_new_tokens = int(max_new_tokens)
        self.blend_alpha = float(blend_alpha)
        self._enc_viz = EncoderAttentionVisualizer(num_heads=3, blend_alpha=blend_alpha)

    @staticmethod
    def _unnormalize_rgb(frame: torch.Tensor, model: torch.nn.Module) -> torch.Tensor:
        cfg = getattr(model, "config", None)
        mean = torch.tensor(getattr(cfg, "img_mean", (0.485, 0.456, 0.406)), device=frame.device, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(getattr(cfg, "img_std", (0.229, 0.224, 0.225)), device=frame.device, dtype=torch.float32).view(3, 1, 1)
        return (frame.float() * std + mean).clamp(0.0, 1.0)  # [3, H, W]

    @staticmethod
    def _infer_grid_hw(n_tokens: int, orig_h: int, orig_w: int) -> tuple[int, int] | None:
        """Find the ``(h_f, w_f)`` divisor pair of ``n_tokens`` closest to ``orig_h / orig_w``."""
        if n_tokens <= 0:
            return None
        side = int(math.isqrt(n_tokens))
        if side * side == n_tokens:
            return side, side
        target_ratio = orig_h / max(orig_w, 1)
        best: tuple[int, int] | None = None
        best_err = float("inf")
        for h_f in range(1, side + 1):
            if n_tokens % h_f != 0:
                continue
            w_f = n_tokens // h_f
            for rh, rw in ((h_f, w_f), (w_f, h_f)):
                err = abs((rh / rw) - target_ratio)
                if err < best_err:
                    best_err = err
                    best = (rh, rw)
        return best

    @torch.no_grad()
    def _extract_spatial_features(self, model: torch.nn.Module, frame_bchw: torch.Tensor) -> torch.Tensor | None:
        """Extract ``[C, H_f, W_f]`` spatial patch features from standalone ViT or NativeVLM."""
        orig_h, orig_w = int(frame_bchw.shape[-2]), int(frame_bchw.shape[-1])
        img_size = int(getattr(getattr(model, "config", None), "img_size", 224))
        inp = (
            F.interpolate(frame_bchw, size=(img_size, img_size), mode="bilinear", align_corners=False)
            if (orig_h, orig_w) != (img_size, img_size)
            else frame_bchw
        )
        vision = getattr(model, "vit_vision_encoder", None)
        if vision is not None:
            feat = encode_spatial_features(vision, inp)  # [1, C, H_f, W_f]
            return feat[0].float()

        vlm = getattr(model, "vlm", None)
        if vlm is not None and hasattr(vlm, "encode_images"):
            try:
                vlm_dtype = next(vlm.parameters()).dtype
                tokens = vlm.encode_images(inp.to(dtype=vlm_dtype))  # [1, N, D]
                if tokens.ndim == 3 and tokens.size(1) > 0:
                    grid = self._infer_grid_hw(int(tokens.size(1)), img_size, img_size)
                    if grid is not None:
                        h_f, w_f = grid
                        return tokens[0].float().t().reshape(tokens.size(-1), h_f, w_f)
            except Exception as exc:
                logger.debug("NativeVLM encode_images skipped in AttentionRolloutVideo: {}", exc)
        return None

    @torch.no_grad()
    def _llm_action_to_image_map(
        self,
        model: torch.nn.Module,
        spatial: torch.Tensor,
        action_hidden: torch.Tensor | None,
        target_hw: tuple[int, int],
    ) -> torch.Tensor:
        """Compute ``[H, W]`` attention heatmap from ``<halo_action>`` onto image patches.

        Uses cosine similarity between the projected ``<halo_action>`` hidden state and
        spatial visual patch tokens (works reliably even when ``qwen3_5`` uses SDPA / linear
        attention layers that do not expose dense attention matrices).
        """
        c, h_f, w_f = spatial.shape
        tokens = spatial.flatten(1).t()  # [N, C]
        if action_hidden is not None:
            q = action_hidden.float().reshape(1, -1)  # [1, D_a]
            vlm = getattr(model, "vlm", None)
            if q.size(-1) != c and vlm is not None and hasattr(vlm, "project_in"):
                proj = vlm.project_in(q.to(next(vlm.parameters()).dtype)).float()  # [1, H_llm]
                q = proj
            if q.size(-1) == c:
                q_proj = F.normalize(q, dim=-1)  # [1, C]
                k_proj = F.normalize(tokens, dim=-1)  # [N, C]
                scores = (q_proj @ k_proj.t()) * 8.0  # [1, N]
                return torch.softmax(scores, dim=-1).view(h_f, w_f)
        # Fallback: norm-weighted patch saliency over spatial tokens.
        norms = tokens.norm(dim=-1)  # [N]
        return torch.softmax(norms, dim=0).view(h_f, w_f)

    def _decode_prompt_and_answer(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        batch: dict[str, Any],
        device: torch.device,
        *,
        amp_dtype: torch.dtype | None = None,
    ) -> tuple[str, str]:
        if tokenizer is None:
            return "(no tokenizer)", "(no output)"
        ids = batch["input_ids"][0].detach().cpu().tolist()
        mask = batch["attention_mask"][0].detach().cpu().tolist() if "attention_mask" in batch else [1] * len(ids)
        real_ids = [tok for tok, m in zip(ids, mask) if m]
        prompt = tokenizer.decode(real_ids, skip_special_tokens=True).replace("\n", " ").strip()
        if len(prompt) > 120:
            prompt = prompt[:117] + "..."

        answer = ""
        try:
            images = batch["images"][:1].to(device)
            full_text = tokenizer.decode(real_ids, skip_special_tokens=False)
            asst_tag = "<|im_start|>assistant\n"
            if asst_tag in full_text:
                prompt_only = full_text[: full_text.rfind(asst_tag) + len(asst_tag)]
                enc = tokenizer(prompt_only, return_tensors="pt", add_special_tokens=False)
                gen_ids = enc["input_ids"].to(device)
                gen_mask = enc["attention_mask"].to(device)
            else:
                gen_ids = batch["input_ids"][:1].to(device)
                gen_mask = batch["attention_mask"][:1].to(device)
            states = batch["states"][:1].to(device)
            autocast_ctx = (
                torch.autocast(device_type=device.type, dtype=amp_dtype)
                if amp_dtype is not None and device.type in ("cuda", "mps")
                else nullcontext()
            )
            with autocast_ctx:
                raw_answer, _ = generate_text(
                    model,
                    tokenizer,
                    images,
                    gen_ids,
                    gen_mask,
                    states,
                    max_new_tokens=self.max_new_tokens,
                    device=device,
                )
            answer = str(raw_answer or "").replace("\n", " ").strip()
        except Exception as exc:
            logger.debug("AttentionRolloutVideo text generation fallback: {}", exc)

        if not answer and "labels" in batch:
            labels = batch["labels"][0].detach().cpu().tolist()
            ans_ids = [tok for tok in labels if tok != -100]
            if ans_ids:
                answer = tokenizer.decode(ans_ids, skip_special_tokens=True).replace("\n", " ").strip()
        if not answer:
            answer = "(action-only / empty)"
        if len(answer) > 120:
            answer = answer[:117] + "..."
        return prompt, answer

    def _overlay(self, rgb_chw: torch.Tensor, heatmap_hw: torch.Tensor) -> np.ndarray:
        _, h, w = rgb_chw.shape
        color_chw = self._enc_viz.colorize(heatmap_hw, (h, w)).to(rgb_chw.device)  # [3, H, W]
        blended = (1.0 - self.blend_alpha) * rgb_chw + self.blend_alpha * color_chw  # [3, H, W]
        return (blended.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)

    def _compose_frame(
        self,
        cam_grids: list[list[np.ndarray]],
        *,
        title: str,
        prompt: str,
        answer: str,
    ) -> np.ndarray:
        """Stack ``cam_grids`` where each camera has 2 horizontal rows of 3 panels each."""
        row_h, total_w, _ = cam_grids[0][0].shape
        panel_w = total_w // self.NUM_COLS
        cam_block_h = self.NUM_ROWS * (self.COL_HEADER_H + row_h)
        raw_h = self.BANNER_H + cam_block_h * len(cam_grids)
        # Pad width/height to multiples of 16 to avoid ffmpeg macro-block resizing warnings.
        pad_w = (16 - (total_w % 16)) % 16
        pad_h = (16 - (raw_h % 16)) % 16
        canvas = np.full((raw_h + pad_h, total_w + pad_w, 3), 18, dtype=np.uint8)

        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)
        draw.text((10, 8), title, fill=(255, 225, 120))
        draw.text((10, 29), f"Prompt: {prompt}", fill=(220, 235, 255))
        draw.text((10, 50), f"Reasoning/Answer: {answer}", fill=(165, 245, 195))

        y = self.BANNER_H
        for cam_rows in cam_grids:
            for row_idx in range(self.NUM_ROWS):
                for col_idx, col_name in enumerate(self.ROW_TITLES[row_idx]):
                    draw.text((col_idx * panel_w + 6, y + 5), col_name, fill=(230, 230, 230))
                y += self.COL_HEADER_H + row_h

        canvas = np.asarray(img, dtype=np.uint8).copy()
        y = self.BANNER_H
        for cam_rows in cam_grids:
            for row_idx in range(self.NUM_ROWS):
                y += self.COL_HEADER_H
                row_img = cam_rows[row_idx]
                canvas[y : y + row_h, : row_img.shape[1]] = row_img
                y += row_h
        return canvas

    def _normalize_episode_frames(
        self,
        episode_frames: list[np.ndarray] | np.ndarray,
        model: torch.nn.Module,
        device: torch.device,
        frame_stride: int,
    ) -> torch.Tensor:
        """Convert uint8 RGB ``[T, H, W, 3]`` episode frames into normalized ``[T', 3, H, W]``."""
        arr = np.asarray(episode_frames[:: max(1, frame_stride)])
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)  # [T', 3, H, W]
        cfg = getattr(model, "config", None)
        mean = torch.tensor(getattr(cfg, "img_mean", (0.485, 0.456, 0.406)), device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(getattr(cfg, "img_std", (0.229, 0.224, 0.225)), device=device, dtype=torch.float32).view(1, 3, 1, 1)
        return (tensor - mean) / std

    def render(
        self,
        output_dir: str | Path,
        *,
        model: torch.nn.Module,
        tokenizer: Any = None,
        batch: dict[str, Any] | None = None,
        device: torch.device | None = None,
        stage_label: str = "training",
        dataset: str = "dataset",
        amp_dtype: torch.dtype | None = None,
        max_steps: int | None = None,
        episode_frames: list[np.ndarray] | np.ndarray | None = None,
        instruction: str | None = None,
        frame_stride: int = 2,
    ) -> Path | None:
        """Render multi-view 2x3 attention video to ``<output_dir>/attention_rollout.{gif,mp4}``."""
        if model is None:
            return None
        has_episode = episode_frames is not None and len(episode_frames) > 0
        if not has_episode and (batch is None or "images" not in batch):
            return None

        target_device = device if device is not None else next(model.parameters()).device
        if has_episode:
            images = self._normalize_episode_frames(episode_frames, model, target_device, frame_stride)
            num_cams = 1
            num_steps = int(images.size(0))
        else:
            images = batch["images"][0].to(target_device)  # [T_total, 3, H, W]
            if images.ndim == 3:
                images = images.unsqueeze(0)
            num_cams = max(1, int(getattr(getattr(model, "config", None), "num_cameras", 1)))
            if images.size(0) % num_cams != 0:
                num_cams = 1
            if num_cams == 1 and "future_frames" in batch and batch["future_frames"] is not None:
                fut = batch["future_frames"][0].to(target_device)
                if fut.ndim == 4 and fut.size(1) == 3 and fut.shape[-2:] == images.shape[-2:]:
                    images = torch.cat([images, fut], dim=0)
            num_steps = max(1, images.size(0) // num_cams)

        if max_steps is not None:
            num_steps = min(num_steps, max_steps)
        _, _, height, width = images.shape

        was_training = model.training
        model.eval()
        try:
            if batch is not None:
                prompt, answer = self._decode_prompt_and_answer(
                    model, tokenizer, batch, target_device, amp_dtype=amp_dtype
                )
            else:
                prompt, answer = (instruction or "(episode rollout)", "(rollout)")
            if instruction:
                prompt = instruction if len(instruction) <= 120 else instruction[:117] + "..."

            action_hidden = None
            autocast_ctx = (
                torch.autocast(device_type=target_device.type, dtype=amp_dtype)
                if amp_dtype is not None and target_device.type in ("cuda", "mps")
                else nullcontext()
            )
            if batch is not None and "input_ids" in batch and "states" in batch:
                with torch.no_grad(), autocast_ctx:
                    try:
                        _, act_h, _, _ = model(
                            images=batch["images"][:1].to(target_device),
                            input_ids=batch["input_ids"][:1].to(target_device),
                            attention_mask=batch["attention_mask"][:1].to(target_device),
                            states=batch["states"][:1].to(target_device),
                            image_mask=batch["image_mask"][:1].to(target_device) if "image_mask" in batch else None,
                        )
                        if act_h is not None:
                            action_hidden = act_h[0, 0]
                    except Exception as exc:
                        logger.debug("AttentionRolloutVideo action_hidden skipped: {}", exc)

            per_cam_len = images.size(0) // num_cams
            video_frames: list[np.ndarray] = []
            for t in range(num_steps):
                cam_grids: list[list[np.ndarray]] = []
                for c in range(num_cams):
                    idx = c * per_cam_len + t
                    frame_n = images[idx : idx + 1]  # [1, 3, H, W]
                    rgb_chw = self._unnormalize_rgb(frame_n[0], model)  # [3, H, W]
                    raw_hwc = (rgb_chw.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)

                    spatial = self._extract_spatial_features(model, frame_n)
                    if spatial is None:
                        fallback = torch.ones((8, 8), device=target_device)
                        panels = [raw_hwc] + [self._overlay(rgb_chw, fallback)] * 5
                    else:
                        attn_maps = self._enc_viz.compute_attention_maps(spatial)  # [mean, h1, h2, h3]
                        while len(attn_maps) < 4:
                            attn_maps.append(attn_maps[-1])
                        llm_map = self._llm_action_to_image_map(model, spatial, action_hidden, (height, width))
                        panels = [
                            raw_hwc,
                            self._overlay(rgb_chw, attn_maps[0]),
                            self._overlay(rgb_chw, attn_maps[1]),
                            self._overlay(rgb_chw, attn_maps[2]),
                            self._overlay(rgb_chw, attn_maps[3]),
                            self._overlay(rgb_chw, llm_map),
                        ]
                    cam_grids.append([
                        np.concatenate(panels[:3], axis=1),  # [H, 3*W, 3]
                        np.concatenate(panels[3:], axis=1),  # [H, 3*W, 3]
                    ])

                title = f"HALE-WAM Attention Rollout | {stage_label} | {dataset} | frame {t + 1}/{num_steps} ({num_cams} cam)"
                video_frames.append(self._compose_frame(cam_grids, title=title, prompt=prompt, answer=answer))

            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            gif_path = out_dir / "attention_rollout.gif"
            imageio.mimsave(str(gif_path), video_frames, duration=1.0 / self.fps, loop=0)
            logger.info("Saved attention rollout video ({} frames, 2x3 grid) -> {}", len(video_frames), gif_path)
            try:
                mp4_path = out_dir / "attention_rollout.mp4"
                imageio.mimsave(str(mp4_path), video_frames, fps=self.fps)
                logger.info("Saved attention rollout MP4 -> {}", mp4_path)
            except Exception:
                pass
            return gif_path
        finally:
            if was_training:
                model.train()
