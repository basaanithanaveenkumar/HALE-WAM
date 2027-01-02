"""Renders VLM-PPO/GRPO before-vs-after rollout GIFs, stage films, and attention rollouts."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import torch
from loguru import logger

from Navik_VLA.core.device import empty_cache, resolve_device
from Navik_VLA.data.datasets.embodiment_slots import EmbodimentSlots
from Navik_VLA.data.datasets.horizon_sampler import HorizonWindowSampler
from Navik_VLA.data.generation.geometry_encoding import (
    MAX_DEPTH_M,
    MIN_DEPTH_M,
    depth_to_display,
    encode_depth,
)
from Navik_VLA.simulation.config.env_config import EnvConfig
from Navik_VLA.simulation.config.scene_config import SceneConfig
from Navik_VLA.simulation.config.task_config import TaskConfig
from Navik_VLA.simulation.tasks import MANIPULATION_TASKS
from Navik_VLA.visualization.epoch.epoch_rl_vis_loader import EpochRlVisLoader
from Navik_VLA.visualization.rollout import (
    ActionCurveView,
    ModelViewFilm,
    RunLabel,
    SceneCamera,
    TaskFilm,
    WorldModelActionFilm,
)
from Navik_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Navik_VLA.visualization.rollout.replan import Replan
from Navik_VLA.visualization.showcase.film_writer import FilmWriter


class EpochRlRolloutRenderer:
    """Replays ``before.npz`` and ``after.npz`` trajectories through MuJoCo and renders RL films."""

    @staticmethod
    def _replay_frames(task, b_pos, a_pos, a_ctrl, a_act, cam_names: tuple[str, ...]):
        renderer = mujoco.Renderer(task.model, 224, 224)
        mean_cfg, std_cfg = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        mean_t, std_t = torch.tensor(mean_cfg).view(3, 1, 1), torch.tensor(std_cfg).view(3, 1, 1)
        b_frames, b_states, b_cmds = [], [], []
        a_frames, a_depth_frames, a_states, a_cmds = [], [], [], []
        cam_buffers: dict[str, list[np.ndarray]] = {c: [] for c in cam_names}
        try:
            for qpos in b_pos:
                task.data.qpos[:] = qpos
                mujoco.mj_forward(task.model, task.data)
                renderer.update_scene(task.data, camera=task.camera_names[0])
                b_frames.append(renderer.render().copy())
                b_states.append(task.arm_state())
                b_cmds.append(np.zeros_like(task.data.ctrl))
            for idx, qpos in enumerate(a_pos):
                task.data.qpos[:] = qpos
                mujoco.mj_forward(task.model, task.data)
                for cname in cam_names:
                    renderer.update_scene(task.data, camera=cname)
                    cam_buffers[cname].append(renderer.render().copy())
                a_frames.append(cam_buffers.get("overhead_cam", cam_buffers[cam_names[0]])[-1])
                renderer.enable_depth_rendering()
                renderer.update_scene(task.data, camera=task.camera_names[0])
                d_m = renderer.render().astype(np.float32).copy()
                renderer.disable_depth_rendering()
                d_valid = np.isfinite(d_m) & (d_m > MIN_DEPTH_M) & (d_m < MAX_DEPTH_M)
                enc_d = np.where(d_valid, encode_depth(np.nan_to_num(d_m, nan=1.0)), 0.0).astype(np.float32)
                d_disp = depth_to_display(torch.from_numpy(enc_d[None, None]), mean_cfg, std_cfg)[0]
                a_depth_frames.append((((d_disp * std_t + mean_t).clamp(0.0, 1.0).permute(1, 2, 0).numpy()) * 255.0).round().astype(np.uint8))
                a_states.append(task.arm_state())
                if a_ctrl is not None and idx < len(a_ctrl):
                    a_cmds.append(a_ctrl[idx])
                elif a_act is not None and idx < len(a_act):
                    a_cmds.append(a_act[idx])
                else:
                    a_cmds.append(np.zeros_like(task.data.ctrl))
        finally:
            renderer.close()
        return b_frames, b_states, b_cmds, a_frames, a_depth_frames, a_states, a_cmds, cam_buffers

    @classmethod
    def render(
        cls,
        out_path: Path,
        config,
        *,
        query_fn,
        gif_width: int,
        prediction_horizon_seconds: float,
        history_horizon_seconds: float,
        num_sample_frames: int,
        model_name: str = "HALE-WAM PPO",
        every: int = 3,
    ) -> list[Path] | None:
        """Render RL rollout films from ``before.npz`` / ``after.npz``, or ``None`` if absent."""
        before_npz, after_npz = out_path / "before.npz", out_path / "after.npz"
        if not (before_npz.is_file() and after_npz.is_file()):
            return None
        with np.load(before_npz) as bdata, np.load(after_npz) as adata:
            if "positions" not in bdata.files or "positions" not in adata.files:
                return None
            b_pos, a_pos = list(bdata["positions"]), list(adata["positions"])
            b_lifts, a_lifts = bdata["lifts"], adata["lifts"]
            a_ctrl = list(adata["ctrl"]) if "ctrl" in adata.files else None
            a_act = np.asarray(adata["actions"], dtype=np.float32) if "actions" in adata.files else None
            a_exp_act = np.asarray(adata["expert_actions"], dtype=np.float32) if "expert_actions" in adata.files else None

        task_cfg = getattr(config, "task", TaskConfig())
        success_h = float(getattr(task_cfg, "success_height", 0.06))
        instruction = getattr(task_cfg, "instruction", "Lift the orange bar.")
        task_kind = getattr(task_cfg, "kind", "lift")
        scene_cfg, env_cfg = getattr(config, "scene", SceneConfig()), getattr(config, "env", EnvConfig())
        task = MANIPULATION_TASKS.get(task_kind)(scene_cfg, env_cfg, task_cfg)
        dev = torch.device(getattr(config, "device", "auto") if getattr(config, "device", "auto") != "auto" else resolve_device("auto"))
        vis_model, vis_tok, amp_dtype = (None, None, None)
        try:
            vis_model, vis_tok, amp_dtype = EpochRlVisLoader.load(out_path, config, instruction, task.state_dim, dev)
        except Exception as exc:
            logger.debug("RL world-model loader skipped ({})", exc)

        from Navik_VLA.simulation.tasks.roboeval_task_suite import RoboEvalTaskSuite

        is_panda = task_kind in RoboEvalTaskSuite.SPECS
        emb_name = "bimanual_panda" if is_panda else "aloha"
        cfg_m = getattr(vis_model, "config", None)
        num_cams = max(1, int(getattr(cfg_m, "num_cameras", 1) or 1))
        multi_cam_tuple = ("head", "left/wrist", "right/wrist") if is_panda else ("overhead_cam", "wrist_cam_left", "wrist_cam_right")
        cam_names = multi_cam_tuple[:num_cams] if num_cams > 1 else (task.camera_names[0],)
        b_frames, b_states, b_cmds, a_frames, a_depth_frames, a_states, a_cmds, cam_buffers = cls._replay_frames(task, b_pos, a_pos, a_ctrl, a_act, cam_names)
        try:
            env_obj = getattr(task, "env", None)
            p_dt = getattr(env_obj, "policy_dt", None)
            if p_dt is None:
                p_dt = getattr(getattr(env_obj, "config", env_cfg), "policy_dt", 0.05)
            sim_fps = max(1, int(round(1.0 / max(1e-6, float(p_dt)))))
            pred_h = float(getattr(cfg_m, "prediction_horizon_seconds", None) or prediction_horizon_seconds)
            hist_h = float(getattr(cfg_m, "history_horizon_seconds", None) or history_horizon_seconds)
            n_hist = max(1, int(getattr(cfg_m, "num_sample_frames", None) or num_sample_frames))
            n_pred = max(1, int(getattr(cfg_m, "num_visual_predict_frames", 6) or 6))
            chunk_len = 16
            sampler = HorizonWindowSampler(fps=float(sim_fps), prediction_horizon_seconds=pred_h, history_horizon_seconds=hist_h, num_sample_frames=n_hist, num_predict_frames=n_pred, action_horizon=chunk_len)
            replan_period = min(6, max(1, sampler.round_half_up(pred_h * sim_fps)))
            b_cmd_arr = np.stack(b_cmds, axis=0) if b_cmds else np.zeros((1, task.model.nu), dtype=np.float32)
            a_cmd_arr = np.stack(a_cmds, axis=0)
            b_replans = [Replan(step=0, history=[b_frames[i] for i in sampler.history_indices(0, len(b_frames))], future=[b_frames[i] for i in sampler.future_indices(0, len(b_frames), num_frames=n_pred)], reply=f"{model_name}: baseline rollout", chunk=b_cmd_arr[: min(chunk_len, len(b_cmd_arr))], gt_chunk=sampler.interpolate_actions(a_exp_act, 0)[0] if (a_exp_act is not None and len(a_exp_act) > 0) else b_cmd_arr[: min(chunk_len, len(b_cmd_arr))], gt_future=[b_frames[i] for i in sampler.future_indices(0, len(b_frames), num_frames=n_pred)])] if b_frames else []
            replans: list[Replan] = []
            for step_idx in (list(range(0, max(1, len(a_frames)), replan_period)) if a_frames else []):
                a_hist_idx, a_fut_idx = sampler.history_indices(step_idx, len(a_frames)), sampler.future_indices(step_idx, len(a_frames), num_frames=n_pred)
                st_hist = np.stack([a_states[i] for i in a_hist_idx], axis=0)
                query_act_mask = EmbodimentSlots.mask(emb_name, int(getattr(cfg_m, "action_dim", 70) or 70)).numpy()
                imagined, imagined_depth, reply, model_chunk = (
                    query_fn(vis_model, vis_tok, [cam_buffers[c][i] for c in cam_names for i in a_hist_idx], list(st_hist), instruction, dev, amp_dtype=amp_dtype, cameras=cam_names if len(cam_names) > 1 else None, frames_per_camera=n_hist, action_dim_mask=query_act_mask)
                    if (vis_model is not None and vis_tok is not None) else (None, None, None, None)
                )
                pred_c = sampler.interpolate_actions(a_act, step_idx)[0] if (a_act is not None and len(a_act) > 0) else (model_chunk[:, slice(*EmbodimentSlots.slice_for(emb_name, int(model_chunk.shape[-1])))] if (model_chunk is not None and model_chunk.shape[-1] >= 14) else a_cmd_arr[step_idx : step_idx + chunk_len])
                gt_c = sampler.interpolate_actions(a_exp_act, step_idx)[0] if (a_exp_act is not None and len(a_exp_act) > 0) else pred_c.copy()
                gt_fut = [a_frames[i] for i in a_fut_idx]
                replans.append(Replan(step=step_idx, history=[a_frames[i] for i in a_hist_idx], future=(imagined or gt_fut)[:n_pred], reply=reply or f"{model_name}: {task_kind} step {step_idx}", chunk=pred_c, future_depth=(imagined_depth or [])[:n_pred], gt_chunk=gt_c, gt_future=gt_fut[:n_pred], gt_future_depth=([a_depth_frames[i] for i in a_fut_idx] if a_depth_frames else [])[:n_pred], state_history=st_hist))

            after_rec = EpisodeRecording(task=task_kind, instruction=instruction, success=bool(len(a_lifts) and a_lifts[-1] >= success_h), frames=a_frames, positions=a_pos, states=a_states, replans=replans, expert=a_exp_act if a_exp_act is not None else a_cmd_arr)
            before_rec = EpisodeRecording(task=task_kind, instruction=instruction, success=bool(len(b_lifts) and b_lifts[-1] >= success_h), frames=b_frames, positions=b_pos, states=b_states, replans=b_replans, expert=a_exp_act if a_exp_act is not None else b_cmd_arr)
            writer, label = FilmWriter(gif_width=max(gif_width, 1280), video=False), RunLabel("MuJoCo · BimanualPanda (CoRL)" if is_panda else "MuJoCo · ALOHA 2", model_name)
            act_mask = EmbodimentSlots.mask(emb_name, after_rec.replans[0].chunk.shape[-1]).numpy() if replans else None
            written = [out_path / "rollout_model_view.gif", out_path / "world_model_action.gif"]
            writer.save(ModelViewFilm(after_rec, ActionCurveView(after_rec, fps=sim_fps, prediction_horizon_seconds=pred_h, history_horizon_seconds=hist_h, action_dim_mask=act_mask), label, fps=sim_fps, truth_label="simulator ground truth", gt_legend="● ground truth (scripted expert)", history_horizon_seconds=hist_h, prediction_horizon_seconds=pred_h).frames(every=every), out_path / "rollout_model_view")
            writer.save(WorldModelActionFilm(after_rec, label, fps=sim_fps, truth_label="simulator ground truth", history_horizon_seconds=hist_h, prediction_horizon_seconds=pred_h, action_dim_mask=act_mask).frames(every=every), out_path / "world_model_action")
            cam, full_writer = SceneCamera(task.model, task.data, task.camera_names), FilmWriter(gif_width=None, video=False)
            try:
                algo = getattr(config, "algorithm", "ppo").upper()
                has_bc = bool(getattr(config, "bc_warm_start", False))
                before_title, after_title = ("BEFORE RL · BEHAVIOR CLONING" if has_bc else "BEFORE RL · INIT"), f"AFTER RL · {algo}"
                full_writer.save(TaskFilm(before_rec, cam, label, single_title=before_title, single_badge_fill=(100, 116, 139), header_title="Before RL · Baseline Policy Rollout").frames(every=every), out_path / "rollout_before_rl")
                full_writer.save(TaskFilm(after_rec, cam, label, single_title=after_title, single_badge_fill=(37, 99, 235), header_title=f"After RL {algo} · Policy Rollout").frames(every=every), out_path / "rollout_after_rl")
                FilmWriter(gif_width=gif_width, video=False).save(TaskFilm(after_rec, cam, label, before_recording=before_rec, before_title=before_title, after_title=after_title, header_title="Behavior Cloning vs. After RL PPO" if has_bc else f"Initial Policy vs. After RL {algo}").frames(every=every), out_path / "rollout_task")
                written.extend([out_path / "rollout_before_rl.gif", out_path / "rollout_after_rl.gif", out_path / "rollout_task.gif"])
            finally:
                cam.close()
            if a_frames:
                try:
                    from Navik_VLA.visualization.rollout.stage_progression_film import (
                        StageProgressionFilm,
                    )

                    StageProgressionFilm.record_stage(out_path, "after_rl", a_frames)
                    StageProgressionFilm.compose_for_experiment(out_path)
                except Exception as exc:
                    logger.warning("RL StageProgressionFilm refresh skipped ({})", exc)
            if vis_model is not None and a_frames:
                try:
                    from Navik_VLA.visualization.attention_rollout_video import AttentionRolloutVideo

                    attn_path = AttentionRolloutVideo().render(out_path, model=vis_model, tokenizer=vis_tok, device=dev, stage_label=getattr(config, "algorithm", "ppo").upper(), dataset=f"simulation ({task_kind})", amp_dtype=amp_dtype, episode_frames=a_frames, instruction=instruction)
                    if attn_path is not None and attn_path.is_file():
                        written.append(attn_path)
                except Exception as exc:
                    logger.warning("RL AttentionRolloutVideo failed ({})", exc)
            return written
        finally:
            if vis_model is not None:
                del vis_model
                empty_cache(str(dev))
