"""Renders MuJoCo and real-dataset model-view / world-model-action / task rollout GIFs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from loguru import logger

from Navik_VLA.data.datasets.horizon_sampler import HorizonWindowSampler
from Navik_VLA.data.datasets.simulation_bc_dataset import SimulationBCDataset
from Navik_VLA.visualization.epoch.epoch_recording_builder import EpochRecordingBuilder
from Navik_VLA.visualization.rollout import (
    ActionCurveView,
    HandPathView,
    ModelViewFilm,
    RunLabel,
    SceneCamera,
    TaskFilm,
    WorldModelActionFilm,
)
from Navik_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Navik_VLA.visualization.rollout.replan import Replan
from Navik_VLA.visualization.showcase.film_writer import FilmWriter
from Navik_VLA.visualization.showcase.image_conversion import to_rgb


class EpochRolloutRenderer:
    """Writes ``rollout_model_view.gif``, ``world_model_action.gif``, and ``rollout_task.gif``."""

    @staticmethod
    def render_mujoco_films(
        out_dir: Path,
        rec: EpisodeRecording,
        env,
        *,
        baseline_recording: EpisodeRecording | None,
        gif_width: int,
        model,
        model_name: str,
        prediction_horizon_seconds: float,
        history_horizon_seconds: float,
        rollout_task: bool = True,
        rollout_model_view: bool = True,
        world_model_action: bool = True,
        epoch: int | None = None,
        stage_label: str = "PRETRAIN",
    ) -> list[Path]:
        """Save MuJoCo rollout films from a prebuilt :class:`EpisodeRecording`."""
        from Navik_VLA.simulation.robots.bimanual_panda_env import BimanualPandaEnv

        written: list[Path] = []
        is_panda = isinstance(env, BimanualPandaEnv)
        label = RunLabel("MuJoCo · BimanualPanda (CoRL)" if is_panda else "MuJoCo · ALOHA 2", model_name)
        writer = FilmWriter(gif_width=gif_width, video=False)
        full_writer = FilmWriter(gif_width=None, video=False)
        sim_fps = max(1, int(round(1.0 / max(1e-6, float(getattr(env, "policy_dt", getattr(getattr(env, "config", None), "policy_dt", 0.1)))))))
        cfg_m = getattr(model, "config", None)
        pred_h = float(getattr(cfg_m, "prediction_horizon_seconds", None) or prediction_horizon_seconds)
        hist_h = float(getattr(cfg_m, "history_horizon_seconds", None) or history_horizon_seconds)
        if rollout_model_view:
            hands_fn = EpochRecordingBuilder.panda_hands_fn(env) if is_panda else EpochRecordingBuilder.aloha_hands_fn(env)
            hand_view = HandPathView(rec, env.model, env.data, hands_fn)
            mv_path = out_dir / "rollout_model_view"
            writer.save(
                ModelViewFilm(rec, hand_view, label, fps=sim_fps, history_horizon_seconds=hist_h, prediction_horizon_seconds=pred_h).frames(every=2),
                mv_path,
            )
            written.append(mv_path.with_suffix(".gif"))
        if world_model_action and rec.replans:
            wm_path = out_dir / "world_model_action"
            FilmWriter(gif_width=max(gif_width, 1280), video=False).save(
                WorldModelActionFilm(rec, label, fps=sim_fps, truth_label="simulator ground truth", history_horizon_seconds=hist_h, prediction_horizon_seconds=pred_h).frames(every=2),
                wm_path,
            )
            written.append(wm_path.with_suffix(".gif"))
        if rollout_task:
            cam_pair = ["head", "front"] if is_panda else ["overhead_cam", "teleoperator_pov"]
            cam = SceneCamera(env.model, env.data, cam_pair)
            try:
                stage_up = stage_label.upper()
                stage_slug = stage_label.strip().lower().replace(" ", "_")
                ep_tag = f"EPOCH {epoch}" if epoch is not None else "CURRENT"
                after_path = out_dir / f"rollout_after_{stage_slug}"
                full_writer.save(
                    TaskFilm(rec, cam, label, single_title=f"AFTER {stage_up} · {ep_tag}", single_badge_fill=(37, 99, 235), header_title=f"After {stage_label.title()} · Policy Rollout").frames(every=2),
                    after_path,
                )
                written.append(after_path.with_suffix(".gif"))
                if baseline_recording is not None:
                    before_path = out_dir / f"rollout_before_{stage_slug}"
                    full_writer.save(
                        TaskFilm(baseline_recording, cam, label, single_title=f"BEFORE {stage_up} · INIT", single_badge_fill=(100, 116, 139), header_title=f"Before {stage_label.title()} · Initial Policy Rollout").frames(every=2),
                        before_path,
                    )
                    written.append(before_path.with_suffix(".gif"))
                    task_path = out_dir / "rollout_task"
                    writer.save(
                        TaskFilm(rec, cam, label, before_recording=baseline_recording, before_title=f"BEFORE {stage_up} · INIT", after_title=f"AFTER {stage_up} · {ep_tag}", header_title=f"{stage_label.title()} Baseline vs. Policy Rollout").frames(every=2),
                        task_path,
                    )
                    written.append(task_path.with_suffix(".gif"))
            finally:
                cam.close()
        return written

    @staticmethod
    def _episode_from_batch(batch: dict, model, tokenizer, dataset_label: str) -> dict:
        cfg = getattr(model, "config", None)
        mean = torch.tensor(getattr(cfg, "img_mean", (0.485, 0.456, 0.406)), dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(getattr(cfg, "img_std", (0.229, 0.224, 0.225)), dtype=torch.float32).view(1, 3, 1, 1)
        seq = batch["images"][0].detach().cpu().float()
        num_cams_b = max(1, int(getattr(cfg, "num_cameras", 1) or 1))
        if num_cams_b > 1 and seq.size(0) >= num_cams_b and seq.size(0) % num_cams_b == 0:
            seq = seq[: seq.size(0) // num_cams_b]
        if batch.get("future_frames") is not None and batch["future_frames"][0].ndim == 4 and batch["future_frames"][0].shape[-2:] == seq.shape[-2:]:
            seq = torch.cat([seq, batch["future_frames"][0].detach().cpu().float()], dim=0)
        px = (seq * std + mean).clamp(0.0, 1.0)
        frames = [(f.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8) for f in px]
        states_arr = batch["states"][0].detach().cpu().float().numpy() if "states" in batch else np.zeros((len(frames), 36), dtype=np.float32)
        actions_arr = batch["actions"][0].detach().cpu().float().numpy() if "actions" in batch else np.zeros((len(frames), 36), dtype=np.float32)
        instr = ""
        if tokenizer is not None and "input_ids" in batch:
            raw_instr = tokenizer.decode(batch["input_ids"][0], skip_special_tokens=True)
            if "Task:" in raw_instr:
                raw_instr = raw_instr.split("Task:")[-1].split("\n")[0].strip()
            elif "user" in raw_instr:
                raw_instr = raw_instr.split("user")[-1].strip()
            instr = raw_instr.split("\n")[0].strip()[:160]
        return {
            "frames": frames, "states": states_arr, "actions": actions_arr,
            "instruction": instr or f"Trained dataset sample ({dataset_label})",
            "task": dataset_label or "dataset", "dataset_label": dataset_label or "dataset", "fps": 10,
        }

    @classmethod
    @torch.no_grad()
    def render_dataset_model_view(
        cls,
        out_dir: Path,
        dataset_obj,
        *,
        query_fn,
        gif_width: int,
        model=None,
        tokenizer=None,
        batch: dict | None = None,
        device: torch.device,
        model_name: str = "HALE-WAM",
        amp_dtype: torch.dtype | None = None,
        dataset_label: str = "",
        max_frames: int = 120,
        prediction_horizon_seconds: float = 3.0,
        history_horizon_seconds: float = 1.0,
        num_sample_frames: int = 3,
        rollout_model_view: bool = True,
        world_model_action: bool = True,
    ) -> tuple[list[Path], list[np.ndarray], str]:
        """Render model-view and world-model-action GIFs on a real dataset episode."""
        if not (rollout_model_view or world_model_action):
            return [], [], ""
        ep = None
        sample_fn = getattr(dataset_obj, "sample_episode", None)
        if sample_fn is not None:
            try:
                ep = sample_fn(max_frames=max_frames)
            except Exception as exc:
                logger.warning("dataset.sample_episode() failed ({}); falling back to batch", exc)
        if ep is None and batch is not None and "images" in batch:
            ep = cls._episode_from_batch(batch, model, tokenizer, dataset_label)
        if not ep or not ep.get("frames"):
            return [], [], ""

        frames = list(ep["frames"])
        depth_frames = list(ep.get("depth_frames") or [])
        batch_gt_depth: list[np.ndarray] = []
        if not depth_frames and batch is not None and batch.get("future_geometry") is not None:
            from Navik_VLA.data.generation.geometry_encoding import depth_to_display

            cfg_d = getattr(model, "config", None)
            mean_d, std_d = tuple(getattr(cfg_d, "img_mean", (0.485, 0.456, 0.406))), tuple(getattr(cfg_d, "img_std", (0.229, 0.224, 0.225)))
            geom = batch["future_geometry"][0, :, :1].detach().float().cpu()
            batch_gt_depth = [to_rgb(depth_to_display(geom[i : i + 1], mean_d, std_d)[0]) for i in range(geom.size(0))]
        states_arr, actions_arr = np.asarray(ep["states"], dtype=np.float32), np.asarray(ep["actions"], dtype=np.float32)
        ctrl_14, act_scale = ep.get("ctrl_14"), ep.get("action_scale")
        instruction = str(ep.get("instruction") or f"Dataset episode ({dataset_label})")
        task_name = str(ep.get("task") or dataset_label or "dataset")
        ds_label = str(ep.get("dataset_label") or dataset_label or task_name)
        fps = max(1, int(ep.get("fps", 15)))

        cfg_m = getattr(model, "config", None)
        pred_h = float(getattr(cfg_m, "prediction_horizon_seconds", None) or prediction_horizon_seconds)
        hist_h = float(getattr(cfg_m, "history_horizon_seconds", None) or history_horizon_seconds)
        n_hist = max(1, int(getattr(cfg_m, "num_sample_frames", None) or num_sample_frames))
        n_pred = max(1, int(getattr(cfg_m, "num_visual_predict_frames", 6) or 6))
        chunk_len = max(1, int(getattr(cfg_m, "action_chunk_size", 16) or 16))
        act_dim = int(actions_arr.shape[1]) if actions_arr.ndim == 2 and actions_arr.size > 0 else int(getattr(cfg_m, "action_dim", 14) or 14)
        sampler = HorizonWindowSampler(fps=float(fps), prediction_horizon_seconds=pred_h, history_horizon_seconds=hist_h, num_sample_frames=n_hist, num_predict_frames=n_pred, action_horizon=chunk_len)
        act_mask = ep.get("action_dim_mask")
        if act_mask is None and batch is not None and batch.get("action_dim_mask") is not None:
            act_mask = batch["action_dim_mask"][0].detach().cpu().numpy()
        replan_period = max(1, sampler.round_half_up(pred_h * fps))
        dt_steps = sampler.pred_frames / max(1, chunk_len)
        replans: list[Replan] = []
        for step_idx in range(0, len(frames), replan_period):
            hist_idx = sampler.history_indices(step_idx, len(frames))
            hist = [frames[i] for i in hist_idx]
            st_hist = states_arr[[min(i, max(len(states_arr) - 1, 0)) for i in hist_idx]] if len(states_arr) > 0 else np.zeros((n_hist, 36), dtype=np.float32)
            imagined, imagined_depth, reply, pred_chunk = (
                query_fn(model, tokenizer, hist, list(st_hist), instruction, device, amp_dtype=amp_dtype, frames_per_camera=n_hist, action_dim_mask=act_mask)
                if (model is not None and tokenizer is not None) else (None, None, None, None)
            )
            fut_idx = sampler.future_indices(step_idx, len(frames), num_frames=n_pred)
            gt_fut = [frames[i] for i in fut_idx]
            gt_fut_depth = [depth_frames[i] for i in fut_idx] if depth_frames else list(batch_gt_depth)
            if ctrl_14 is not None and len(ctrl_14) > 0:
                ctrl_arr = np.asarray(ctrl_14, dtype=np.float32)
                emb_name = "bimanual_panda" if (ctrl_arr.ndim == 2 and ctrl_arr.shape[1] == 16) else "simulation_bc"
                gt_chunk, _ = SimulationBCDataset.compute_gt_chunk(
                    ctrl_arr,
                    np.asarray(act_scale, dtype=np.float32) if act_scale is not None else None,
                    step_idx, dt_steps, chunk_len, act_dim, embodiment=emb_name,
                )
            elif len(actions_arr) > 0:
                gt_chunk, _ = sampler.interpolate_actions(actions_arr, step_idx)
            else:
                gt_chunk = np.zeros((chunk_len, act_dim), dtype=np.float32)
            replans.append(Replan(
                step=step_idx, history=hist[:n_hist], future=(imagined or gt_fut)[:n_pred],
                reply=reply or f"{model_name}: step {step_idx}/{max(len(frames) - 1, 1)}",
                chunk=pred_chunk if pred_chunk is not None else gt_chunk.copy(),
                future_depth=(imagined_depth or [])[:n_pred], gt_chunk=gt_chunk,
                gt_future=gt_fut[:n_pred], gt_future_depth=gt_fut_depth[:n_pred], state_history=st_hist,
            ))

        rec = EpisodeRecording(
            task=task_name, instruction=instruction, success=None, frames=frames,
            positions=[np.zeros(1, dtype=np.float32) for _ in frames],
            states=list(states_arr) if len(states_arr) == len(frames) else [states_arr[0] for _ in frames],
            replans=replans, expert=actions_arr,
        )
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        writer = FilmWriter(gif_width=max(gif_width, 1280), video=False)
        if rollout_model_view:
            mv_path = out_dir / "rollout_model_view"
            writer.save(ModelViewFilm(rec, ActionCurveView(rec, fps=fps, prediction_horizon_seconds=pred_h, history_horizon_seconds=hist_h, action_dim_mask=act_mask), RunLabel(ds_label, model_name), fps=fps, truth_label="ground truth (dataset)", gt_legend="● ground truth (dataset)", history_horizon_seconds=hist_h, prediction_horizon_seconds=pred_h).frames(every=2), mv_path)
            written.append(mv_path.with_suffix(".gif"))
        if world_model_action and rec.replans:
            wm_path = out_dir / "world_model_action"
            writer.save(WorldModelActionFilm(rec, RunLabel(ds_label, model_name), fps=fps, truth_label="ground truth (dataset)", history_horizon_seconds=hist_h, prediction_horizon_seconds=pred_h, action_dim_mask=act_mask).frames(every=2), wm_path)
            written.append(wm_path.with_suffix(".gif"))
        return written, list(frames), instruction
