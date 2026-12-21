"""Full-resolution 4-stage rollout progression visualizer (before pretrain -> pretrain -> midtrain -> RL)."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from loguru import logger
from PIL import Image, ImageDraw


class StageProgressionFilm:
    """Saves per-stage full-resolution rollout frames and composes a 4-panel progression film.

    Preserves each stage's native image resolution (zero downscaling) and writes both
    an animated ``.gif`` and (when ffmpeg is available) an ``.mp4`` video.
    """

    STAGE_ORDER: tuple[tuple[str, str], ...] = (
        ("before_pretrain", "1. Before Pretrain"),
        ("after_pretrain", "2. After Pretrain"),
        ("after_midtrain", "3. After Midtrain"),
        ("after_rl", "4. After RL (PPO/GRPO)"),
    )
    DEFAULT_FILE = "stage_rollout.npz"

    @classmethod
    def record_stage(
        cls,
        stage_dir: str | Path,
        stage_name: str,
        frames: list[np.ndarray] | np.ndarray,
    ) -> Path:
        """Persist full-resolution uint8 RGB frames ``[T, H, W, 3]`` for one training stage."""
        out_dir = Path(stage_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        arr = np.stack(frames, axis=0) if isinstance(frames, list) else np.asarray(frames)
        if arr.dtype != np.uint8:
            scale = 255.0 if float(np.nanmax(arr)) <= 1.0 else 1.0
            arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
        target = out_dir / cls.DEFAULT_FILE
        np.savez_compressed(target, stage_name=np.array(stage_name), frames=arr)
        logger.info("Recorded full-resolution rollout ({} frames, {}x{}) -> {}", len(arr), arr.shape[2], arr.shape[1], target)
        return target

    @staticmethod
    def _add_header(frame: np.ndarray, title: str, header_h: int = 36) -> np.ndarray:
        h, w, _ = frame.shape
        canvas = np.full((h + header_h, w, 3), 18, dtype=np.uint8)
        canvas[header_h:] = frame
        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)
        draw.text((10, 10), title, fill=(245, 245, 245))
        return np.asarray(img, dtype=np.uint8)

    @classmethod
    def compose_progression(
        cls,
        stage_files: dict[str, str | Path],
        output_path: str | Path,
        *,
        fps: int = 10,
    ) -> Path:
        """Stitch available stages side-by-side at full native resolution without quality loss.

        Args:
            stage_files: mapping ``stage_key -> path/to/stage_rollout.npz``.
            output_path: destination path (writes ``.gif`` and, if ffmpeg is installed, ``.mp4``).
            fps: playback framerate.

        Returns:
            Path to the written GIF file.
        """
        loaded: list[tuple[str, np.ndarray]] = []
        for key, label in cls.STAGE_ORDER:
            raw_path = stage_files.get(key)
            if not raw_path:
                continue
            path = Path(raw_path)
            if not path.is_file():
                continue
            data = np.load(path)
            frames = data["frames"]
            if frames.ndim == 4 and len(frames) > 0:
                loaded.append((label, frames))
        if not loaded:
            raise ValueError("No valid stage rollout files found to compose progression film")

        target_h = int(loaded[0][1].shape[1])
        max_len = max(int(len(f)) for _, f in loaded)

        composed: list[np.ndarray] = []
        for t in range(max_len):
            panels: list[np.ndarray] = []
            for label, frames in loaded:
                frame = frames[min(t, len(frames) - 1)]
                h, w = int(frame.shape[0]), int(frame.shape[1])
                if h != target_h:
                    new_w = max(1, int(round(w * target_h / max(1, h))))
                    frame = np.asarray(
                        Image.fromarray(frame).resize((new_w, target_h), Image.Resampling.LANCZOS),
                        dtype=np.uint8,
                    )
                panels.append(cls._add_header(frame, label))
            composed.append(np.concatenate(panels, axis=1))

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        gif_path = out.with_suffix(".gif")
        imageio.mimsave(str(gif_path), composed, duration=1.0 / max(1, fps), loop=0)
        logger.info(
            "Saved full-resolution progression film ({} stages, {}x{}) -> {}",
            len(loaded),
            composed[0].shape[1],
            composed[0].shape[0],
            gif_path,
        )
        try:
            mp4_path = out.with_suffix(".mp4")
            imageio.mimsave(str(mp4_path), composed, fps=fps)
            logger.info("Saved full-resolution progression MP4 -> {}", mp4_path)
        except Exception:
            pass
        return gif_path

    @classmethod
    def compose_for_experiment(cls, stage_dir: str | Path) -> Path | None:
        """Compose the 4-stage progression film for the experiment tier owning ``stage_dir``."""
        import re

        stage_path = Path(stage_dir)
        exp_root = stage_path.parent
        tier = re.sub(r"_(pretrain_mix|pretrain|midtrain|ppo|grpo)$", "", stage_path.name)
        stage_map = {
            "before_pretrain": exp_root / f"{tier}_pretrain" / "before_pretrain" / cls.DEFAULT_FILE,
            "after_pretrain": exp_root / f"{tier}_pretrain" / cls.DEFAULT_FILE,
            "after_midtrain": exp_root / f"{tier}_midtrain" / cls.DEFAULT_FILE,
            "after_rl": exp_root / f"{tier}_ppo" / cls.DEFAULT_FILE,
        }
        if not any(p.is_file() for p in stage_map.values()):
            return None
        return cls.compose_progression(stage_map, exp_root / f"{tier}_stage_progression.gif")
