"""Generate default per-epoch visualizations: quadrant.gif, rollout_model_view.gif, rollout_task.gif."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from loguru import logger

from Navik_VLA.core.device import resolve_device
from Navik_VLA.simulation.config.env_config import EnvConfig
from Navik_VLA.simulation.config.scene_config import SceneConfig
from Navik_VLA.visualization.epoch.epoch_bimanual_renderer import EpochBimanualRenderer
from Navik_VLA.visualization.epoch.epoch_diagnostics_renderer import EpochDiagnosticsRenderer
from Navik_VLA.visualization.epoch.epoch_recording_builder import EpochRecordingBuilder
from Navik_VLA.visualization.epoch.epoch_rl_rollout_renderer import EpochRlRolloutRenderer
from Navik_VLA.visualization.epoch.epoch_rl_vis_loader import EpochRlVisLoader
from Navik_VLA.visualization.epoch.epoch_rollout_renderer import EpochRolloutRenderer
from Navik_VLA.visualization.epoch.epoch_scene_querier import EpochSceneQuerier
from Navik_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Navik_VLA.visualization.showcase.film_writer import FilmWriter
from Navik_VLA.visualization.showcase.prediction_collector import PredictionCollector
from Navik_VLA.visualization.showcase.quadrant_film import BatchQuadrantFilm


def _default_device() -> torch.device:
    """Resolve the best available compute device (CUDA, ROCm, MPS, or CPU)."""
    return resolve_device("auto")


class EpochVisualizer:
    """Renders the default per-epoch GIFs: quadrant, rollout_model_view, world_model_action, rollout_task."""

    _aloha_hands_fn = staticmethod(EpochRecordingBuilder.aloha_hands_fn)
    _normalise_mujoco_frames = staticmethod(EpochSceneQuerier.normalise_mujoco_frames)
    _encode_aloha_state = staticmethod(EpochSceneQuerier.encode_aloha_state)
    _rollout_bimanual = staticmethod(EpochBimanualRenderer.rollout_bimanual)
    _load_rl_vis_model = staticmethod(EpochRlVisLoader.load)

    def __init__(
        self,
        gif_width: int = 860,
        rollout_steps: int = 150,
        max_new_tokens: int = 16,
        generate_text: bool = True,
        sim_task: str = "lift_pot",
        sim_num_tasks: int = 50,
        prediction_horizon_seconds: float = 3.0,
        history_horizon_seconds: float = 1.0,
        num_sample_frames: int = 3,
        sim_cameras: tuple[str, ...] = ("head", "left/wrist", "right/wrist"),
        gripper_init_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.gif_width = gif_width
        self.rollout_steps = rollout_steps
        self.max_new_tokens = max_new_tokens
        self.generate_text = generate_text
        self.sim_task = sim_task
        self.sim_num_tasks = sim_num_tasks
        self.prediction_horizon_seconds = float(prediction_horizon_seconds)
        self.history_horizon_seconds = float(history_horizon_seconds)
        self.num_sample_frames = max(1, int(num_sample_frames))
        self.sim_cameras = tuple(sim_cameras) if sim_cameras else ("head", "left/wrist", "right/wrist")
        self.gripper_init_offset = tuple(float(v) for v in gripper_init_offset)
        self._baseline_recording: EpisodeRecording | None = None
        self.last_episode_frames: list[np.ndarray] = []
        self.last_episode_instruction: str = ""
        self.last_dataset_episode_frames: list[np.ndarray] = []
        self.last_dataset_instruction: str = ""

    def _query_model_on_scene(self, model, tokenizer, scene_frames, raw_state, instruction, device, **kwargs):
        return EpochSceneQuerier.query(
            model, tokenizer, scene_frames, raw_state, instruction, device,
            num_sample_frames=self.num_sample_frames, max_new_tokens=self.max_new_tokens,
            do_generate_text=self.generate_text, **kwargs,
        )

    def _build_recording(self, model, tokenizer, batch, device, model_name, *, amp_dtype=None, stage_label="PRETRAIN", step_with_model=None):
        rec, env = EpochRecordingBuilder.build(
            query_fn=self._query_model_on_scene, model=model, tokenizer=tokenizer, batch=batch,
            device=device, model_name=model_name, sim_task=self.sim_task, sim_num_tasks=self.sim_num_tasks,
            sim_cameras=self.sim_cameras, rollout_steps=self.rollout_steps,
            prediction_horizon_seconds=self.prediction_horizon_seconds,
            history_horizon_seconds=self.history_horizon_seconds,
            num_sample_frames=self.num_sample_frames, gripper_init_offset=self.gripper_init_offset,
            amp_dtype=amp_dtype, step_with_model=step_with_model,
        )
        if stage_label.upper() != "INIT":
            self.last_episode_frames = list(rec.frames)
            self.last_episode_instruction = rec.instruction
        return rec, env

    def capture_baseline(self, *, model=None, tokenizer=None, batch=None, device=None, model_name="HALE-WAM", amp_dtype=None, rollout_steps=None) -> None:
        """Capture the Epoch 0 (initial weights) rollout so every epoch compares against init."""
        dev = torch.device(device) if device is not None else _default_device()
        saved_steps = self.rollout_steps
        if rollout_steps is not None:
            self.rollout_steps = rollout_steps
        try:
            rec, _ = self._build_recording(model, tokenizer, batch, dev, model_name, amp_dtype=amp_dtype, stage_label="INIT", step_with_model=True)
            self._baseline_recording = rec
        except Exception as exc:
            logger.warning("skipping Epoch 0 baseline rollout capture ({})", exc)
        finally:
            self.rollout_steps = saved_steps

    def render_rollouts(
        self, out_dir: Path, *, model=None, tokenizer=None, batch=None, device=None,
        model_name="HALE-WAM", rollout_task=True, rollout_model_view=True,
        world_model_action=True, epoch=None, amp_dtype=None, stage_label="PRETRAIN", step_with_model=True,
    ) -> list[Path]:
        """Render ``rollout_model_view.gif``, ``world_model_action.gif``, and ``rollout_task.gif``."""
        if not (rollout_task or rollout_model_view or world_model_action):
            return []
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dev = torch.device(device) if device is not None else _default_device()
        try:
            rec, env = self._build_recording(model, tokenizer, batch, dev, model_name, amp_dtype=amp_dtype, stage_label=stage_label, step_with_model=step_with_model)
        except Exception as exc:
            logger.warning("skipping MuJoCo rollout visualizations ({})", exc)
            return []
        return EpochRolloutRenderer.render_mujoco_films(
            out_dir, rec, env, baseline_recording=self._baseline_recording, gif_width=self.gif_width,
            model=model, model_name=model_name, prediction_horizon_seconds=self.prediction_horizon_seconds,
            history_horizon_seconds=self.history_horizon_seconds, rollout_task=rollout_task,
            rollout_model_view=rollout_model_view, world_model_action=world_model_action,
            epoch=epoch, stage_label=stage_label,
        )

    @torch.no_grad()
    def render_dataset_model_view(self, out_dir: Path, dataset_obj, *, model=None, tokenizer=None, batch=None, device=None, model_name="HALE-WAM", amp_dtype=None, dataset_label="", max_frames=120, rollout_model_view=True, world_model_action=True) -> list[Path]:
        """Render ``rollout_model_view.gif`` and ``world_model_action.gif`` on a real dataset episode."""
        dev = torch.device(device) if device is not None else _default_device()
        written, frames, instruction = EpochRolloutRenderer.render_dataset_model_view(
            out_dir, dataset_obj, query_fn=self._query_model_on_scene, gif_width=self.gif_width,
            model=model, tokenizer=tokenizer, batch=batch, device=dev, model_name=model_name,
            amp_dtype=amp_dtype, dataset_label=dataset_label, max_frames=max_frames,
            prediction_horizon_seconds=self.prediction_horizon_seconds,
            history_horizon_seconds=self.history_horizon_seconds,
            num_sample_frames=self.num_sample_frames,
            rollout_model_view=rollout_model_view, world_model_action=world_model_action,
        )
        if frames:
            self.last_dataset_episode_frames, self.last_dataset_instruction = frames, instruction
        return written

    @torch.no_grad()
    def render_epoch(
        self, output_dir: Path, epoch: int, global_step: int, *, model=None, tokenizer=None, batch=None,
        device=None, pace=1.0, diffusion_steps=None, quadrant=True, rollout_model_view=True,
        world_model_action=True, rollout_task=True, attention_rollout=True, amp_dtype=None,
        stage_label="PRETRAIN", dataset="", train_dataset=None,
    ) -> list[Path]:
        """Render all per-epoch GIFs and diagnostic plots, keeping top-level copies synced."""
        folder = Path(output_dir) / f"vis_epoch{epoch}"
        folder.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        dev = torch.device(device) if device is not None else _default_device()
        if quadrant and model is not None and tokenizer is not None and batch is not None and "images" in batch:
            was_training = model.training
            model.eval()
            try:
                with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    moment = PredictionCollector(model, tokenizer, dev, generate_text=self.generate_text).collect(batch, 0, f"epoch {epoch} · step {global_step:,}", diffusion_steps)
                q_path = folder / "quadrant"
                FilmWriter(self.gif_width, video=False).save(BatchQuadrantFilm(moment, pace, dataset=dataset).frames(), q_path)
                written.append(q_path.with_suffix(".gif"))
            except Exception as exc:
                logger.warning("epoch quadrant visualization failed ({})", exc)
            finally:
                model.train(was_training)

        model_name = getattr(getattr(model, "config", None), "llm_backbone", None) or "HALE-WAM"
        sim_mv, sim_wm = rollout_model_view, world_model_action
        if (rollout_model_view or world_model_action) and train_dataset is not None:
            ds_written = self.render_dataset_model_view(folder, train_dataset, model=model, tokenizer=tokenizer, batch=batch, device=dev, model_name=model_name, amp_dtype=amp_dtype, dataset_label=dataset, rollout_model_view=rollout_model_view, world_model_action=world_model_action)
            if ds_written:
                written.extend(ds_written)
                sim_mv, sim_wm = False, False
        written.extend(self.render_rollouts(folder, model=model, tokenizer=tokenizer, batch=batch, device=dev, model_name=model_name, rollout_task=rollout_task, rollout_model_view=sim_mv, world_model_action=sim_wm, epoch=epoch, amp_dtype=amp_dtype, stage_label=stage_label))
        if attention_rollout and model is not None:
            try:
                from Navik_VLA.visualization.attention_rollout_video import AttentionRolloutVideo

                use_inf = bool(self.last_episode_frames) and (stage_label.upper() != "PRETRAIN" or str(dataset).startswith("simulation"))
                attn_path = AttentionRolloutVideo().render(folder, model=model, tokenizer=tokenizer, batch=batch, device=dev, stage_label=stage_label, dataset=dataset, amp_dtype=amp_dtype, episode_frames=self.last_episode_frames if use_inf else (self.last_dataset_episode_frames or self.last_episode_frames or None), instruction=self.last_episode_instruction if use_inf else (self.last_dataset_instruction or self.last_episode_instruction or None))
                if attn_path is not None and attn_path.is_file():
                    written.append(attn_path)
            except Exception as exc:
                logger.warning("epoch AttentionRolloutVideo failed ({})", exc)
        written.extend(EpochDiagnosticsRenderer.render(folder, Path(output_dir), model=model, batch=batch, device=dev, epoch=epoch, prediction_horizon_seconds=self.prediction_horizon_seconds, amp_dtype=amp_dtype))
        root_out = Path(output_dir)
        for path in written:
            dst = root_out / path.name
            if dst != path:
                dst.write_bytes(path.read_bytes())
            mp4 = path.with_suffix(".mp4")
            if mp4.is_file() and (root_out / mp4.name) != mp4:
                (root_out / mp4.name).write_bytes(mp4.read_bytes())
        if written:
            logger.info("epoch {} visualizations -> {}", epoch, ", ".join(map(str, written)))
        return written

    def _render_diagnostics(self, folder: Path, root_out: Path, *, model, batch, device, epoch, amp_dtype=None) -> list[Path]:
        return EpochDiagnosticsRenderer.render(folder, root_out, model=model, batch=batch, device=device, epoch=epoch, prediction_horizon_seconds=self.prediction_horizon_seconds, amp_dtype=amp_dtype)

    @torch.no_grad()
    def render_bimanual_actor(self, out_dir: str | Path, actor: torch.nn.Module, scene_cfg: SceneConfig, env_cfg: EnvConfig, *, bc_actor=None, seed=10000, max_steps=None, model_name="HALE-WAM PPO", every=4, before_title="BEFORE RL · BEHAVIOR CLONING", after_title="AFTER RL · PPO", header_title=None) -> list[Path]:
        """Roll out a bimanual Actor in MuJoCo and write all 3 default GIFs."""
        return EpochBimanualRenderer.render(out_dir, actor, scene_cfg, env_cfg, gif_width=self.gif_width, bc_actor=bc_actor, seed=seed, max_steps=max_steps, model_name=model_name, every=every, before_title=before_title, after_title=after_title, header_title=header_title)

    def render_vlm_ppo_rollouts(self, out_dir: str | Path, config, *, model_name: str = "HALE-WAM PPO", every: int = 3) -> list[Path]:
        """Render ``rollout_model_view.gif``, ``world_model_action.gif``, ``rollout_task.gif``, and ``attention_rollout.gif``."""
        out_path = Path(out_dir)
        result = EpochRlRolloutRenderer.render(out_path, config, query_fn=self._query_model_on_scene, gif_width=self.gif_width, prediction_horizon_seconds=self.prediction_horizon_seconds, history_horizon_seconds=self.history_horizon_seconds, num_sample_frames=self.num_sample_frames, model_name=model_name, every=every)
        if result is not None:
            return result
        if self._baseline_recording is None:
            self.capture_baseline(model_name=model_name, rollout_steps=min(20, self.rollout_steps))
        return self.render_rollouts(out_path, model_name=model_name)
