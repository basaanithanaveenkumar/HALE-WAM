"""Builds a config-driven showcase :class:`Episode` from an architecture YAML and ALOHA sim rollout."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from loguru import logger

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.training.model_factory import ModelFactory
from Navik_VLA.training.train_arg_parser import parse_args as parse_train_args
from Navik_VLA.visualization.showcase.decoder_info import DecoderInfo
from Navik_VLA.visualization.showcase.episode import Episode
from Navik_VLA.visualization.showcase.prediction import ShowcasePrediction


def _depth_to_rgb(depth: np.ndarray) -> np.ndarray:
    """Colorise a metric MuJoCo depth buffer ``[H, W]`` into ``uint8 [H, W, 3]``."""
    import cv2

    finite = np.nan_to_num(depth, nan=3.0, posinf=3.0, neginf=0.5)
    fg = finite[finite < 5.0]
    lo = float(np.percentile(fg, 2)) if fg.size else 0.5
    hi = float(np.percentile(fg, 96)) if fg.size else 2.2
    norm = np.clip((finite - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
    colored_bgr = cv2.applyColorMap((255 * (1.0 - norm)).astype(np.uint8), cv2.COLORMAP_TURBO)
    return colored_bgr[:, :, ::-1].copy()


def _synthetic_rollout(length: int = 80, width: int = 640, height: int = 360) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    """Deterministic fallback rollout used only when MuJoCo/menagerie assets are unavailable."""
    t = np.linspace(0.0, 1.0, length)
    rgb_frames, depth_frames = [], []
    for k, frac in enumerate(t):
        img = np.full((height, width, 3), 24, dtype=np.uint8)
        cx = int(140 + 360 * frac)
        cy = int(200 - 70 * np.sin(np.pi * frac))
        cv2.rectangle(img, (110, 210), (170, 320), (45, 45, 55), -1)
        cv2.rectangle(img, (470, 210), (530, 320), (45, 95, 195), -1)
        cv2.rectangle(img, (cx - 42, cy - 12), (cx + 42, cy + 12), (240, 110, 40), -1)
        rgb_frames.append(img)
        depth_frames.append(_depth_to_rgb(1.5 - 0.5 * (cy / height) + np.zeros((height, width), np.float32)))
    states = np.stack([np.sin(t * 2.0 + i * 0.4) for i in range(14)], axis=1).astype(np.float32)
    actions = np.diff(states, axis=0, prepend=states[:1]).astype(np.float32)
    return rgb_frames, depth_frames, states, actions


class ArchitectureEpisodeBuilder:
    """Produces a real visual :class:`Episode` tailored to any ``NavikVLMConfig`` architecture.

    Args:
        config: resolved :class:`NavikVLMConfig`.
        label: short config/architecture identifier printed in the diagram footnote.
        history: observed past frames in each moment.
        stride: steps between frames.
        moments: number of keyframes to include in the film.
        seed: MuJoCo rollout seed.
    """

    def __init__(
        self,
        config: NavikVLMConfig,
        label: str,
        *,
        history: int = 3,
        stride: int = 5,
        moments: int = 1,
        seed: int = 0,
    ) -> None:
        self.config = config
        self.label = label
        self.history = history
        self.stride = stride
        self.moments = max(1, moments)
        self.seed = seed

    @classmethod
    def from_yaml(
        cls,
        config_path: str | Path,
        *,
        model_options: list[str] | None = None,
        history: int = 3,
        stride: int = 5,
        moments: int = 1,
        seed: int = 0,
    ) -> ArchitectureEpisodeBuilder:
        """Load any YAML under ``configs/`` into ``NavikVLMConfig`` via :class:`ModelFactory`."""
        argv = ["--config", str(config_path)]
        for item in model_options or ():
            argv.extend(["--model_option", item])
        train_args = parse_train_args(argv)
        model_config = ModelFactory(train_args).config()
        try:
            label = str(Path(config_path).resolve().relative_to(Path.cwd().resolve()))
        except ValueError:
            label = str(config_path)
        return cls(
            model_config,
            label,
            history=history,
            stride=stride,
            moments=moments,
            seed=seed,
        )

    def _record_mujoco_episode(
        self,
        width: int = 640,
        height: int = 360,
    ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
        """Run one scripted ALOHA Bar-Transfer episode capturing RGB + MuJoCo metric depth."""
        from Navik_VLA.simulation.config.env_config import EnvConfig
        from Navik_VLA.simulation.config.scene_config import SceneConfig
        from Navik_VLA.simulation.config.task_config import TaskConfig
        from Navik_VLA.simulation.tasks.transfer_task import TransferTask

        scene = SceneConfig()
        env_cfg = EnvConfig(max_steps=135)
        task_cfg = TaskConfig(kind="transfer", max_steps=135)
        task = TransferTask(scene, env_cfg, task_cfg)
        task.reset(self.seed)
        task.prepare_expert()

        rgb_renderer = mujoco.Renderer(task.model, height=height, width=width)
        depth_renderer = mujoco.Renderer(task.model, height=height, width=width)
        depth_renderer.enable_depth_rendering()

        rgbs, depths, states, actions = [], [], [], []
        try:
            for step_idx in range(task_cfg.max_steps):
                act = task.expert_action(step_idx)
                rgb_renderer.update_scene(task.data, camera=task.camera)
                depth_renderer.update_scene(task.data, camera=task.camera)
                rgbs.append(rgb_renderer.render().copy())
                depths.append(_depth_to_rgb(depth_renderer.render()))
                states.append(task.data.qpos[task.env.arm_qadr].astype(np.float32).copy())
                actions.append(act.astype(np.float32).copy())
                task.step(act)
                if task.env.is_success():
                    break
        finally:
            rgb_renderer.close()
            depth_renderer.close()

        return rgbs, depths, np.stack(states), np.stack(actions)

    def build(self) -> Episode:
        """Assemble the architecture-aware :class:`Episode`."""
        try:
            rgbs, depths, states, actions = self._record_mujoco_episode()
            source = "MuJoCo ALOHA TransferTask rollout"
        except Exception as exc:
            logger.warning("MuJoCo rollout unavailable ({}); falling back to synthetic frames", exc)
            rgbs, depths, states, actions = _synthetic_rollout()
            source = "synthetic walkthrough rollout"

        info = DecoderInfo.from_config(self.config)
        chunk = max(1, int(self.config.action_chunk_size))
        n_future = max(1, int(self.config.num_visual_predict_frames))
        n_steps = max(1, int(self.config.dit_num_sample_steps))
        fps = 25.0

        margin_left = (self.history - 1) * self.stride
        margin_right = max(chunk, n_future * self.stride) + 1
        max_anchor = max(margin_left, len(rgbs) - margin_right)
        if self.moments == 1:
            picks = np.array([int(margin_left + 0.42 * (max_anchor - margin_left))], dtype=int)
        else:
            picks = np.unique(np.linspace(margin_left, max_anchor, self.moments).round().astype(int))

        instruction = "Carry the orange bar from the start stand to the goal stand."
        reply = self._reply_for(info, instruction)
        footnote = f"architecture walkthrough ({self.label})  ·  {source}"

        noise_rng = np.random.default_rng(self.seed + 7)
        import cv2

        moments_out: list[ShowcasePrediction] = []
        for anchor in picks.tolist():
            ctx = [rgbs[max(0, anchor - (self.history - 1 - k) * self.stride)] for k in range(self.history)]
            fut = []
            for f in range(n_future):
                idx = min(len(rgbs) - 1, anchor + (f + 1) * self.stride)
                if info.depth_action_consistency:
                    left_half = cv2.resize(rgbs[idx], (320, 360))
                    right_half = cv2.resize(depths[idx], (320, 360))
                    cv2.putText(left_half, "RGB", (14, 342), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(right_half, "DEPTH", (14, 342), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                    fut.append(np.concatenate([left_half, right_half], axis=1))
                else:
                    fut.append(rgbs[idx])

            sampling: list[list[np.ndarray]] = []
            for target_img in fut:
                h, w, _ = target_img.shape
                coarse = noise_rng.integers(50, 215, size=(max(4, h // 16), max(4, w // 16), 3), dtype=np.uint8)
                x0 = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_NEAREST)
                path = [x0]
                for step in range(1, n_steps + 1):
                    w_blend = step / n_steps
                    frame = np.clip(x0.astype(np.float32) * (1.0 - w_blend) + target_img.astype(np.float32) * w_blend, 0, 255).astype(np.uint8)
                    path.append(frame)
                sampling.append(path)

            act_slice = actions[anchor : anchor + chunk]
            if len(act_slice) < chunk:
                pad = np.repeat(act_slice[-1:], chunk - len(act_slice), axis=0)
                act_slice = np.concatenate([act_slice, pad], axis=0)

            moments_out.append(
                ShowcasePrediction(
                    instruction=instruction,
                    context=ctx,
                    future=fut,
                    sampling=sampling,
                    state=states[anchor],
                    true_actions=act_slice,
                    predicted_actions=act_slice,
                    footnote=footnote,
                    predicted_answer=reply,
                    seconds=float(anchor / fps),
                )
            )

        return Episode(
            moments_out,
            history_seconds=(self.history - 1) * self.stride / fps,
            future_seconds=n_future * self.stride / fps,
            duration=len(rgbs) / fps,
            aspect=16 / 9,
            state_low=states.min(axis=0),
            state_high=states.max(axis=0),
            decoder=info,
        )

    @staticmethod
    def _reply_for(info: DecoderInfo, instruction: str) -> str:
        """Concise model response reflecting action-token / consistency modes."""
        if info.depth_action_consistency:
            return "Grasping bar; aligning depth warp with 16-step chunk."
        if info.kind == "omni" and info.omni_pre_projector_lift:
            return "Lifting Omni vision to BEV; carrying bar to goal stand."
        if info.kind == "omni":
            return "Omni encoding frames directly; carrying bar to goal."
        if info.use_action_tokens:
            return "Carrying orange bar <act_128> <act_142> <act_119>"
        return instruction
