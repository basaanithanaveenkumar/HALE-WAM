"""Generate default per-epoch visualizations: quadrant.gif, rollout_model_view.gif, rollout_task.gif."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from Halo_VLA.data.generation.geometry_encoding import MAX_DEPTH_M, MIN_DEPTH_M, depth_to_display, encode_depth
from Halo_VLA.data.datasets.embodiment_slots import EmbodimentSlots
from Halo_VLA.data.datasets.horizon_sampler import HorizonWindowSampler
from Halo_VLA.data.datasets.simulation_bc_dataset import SimulationBCDataset
from Halo_VLA.core.device import empty_cache, resolve_device
from Halo_VLA.evaluation.rollout.hand_pose import HandPose
from Halo_VLA.nn.models.visual_prediction.observed_frame import last_observed_frame
from Halo_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Halo_VLA.simulation.config.env_config import EnvConfig
from Halo_VLA.simulation.config.scene_config import SceneConfig
from Halo_VLA.simulation.config.task_config import TaskConfig
from Halo_VLA.simulation.tasks import MANIPULATION_TASKS
from Halo_VLA.visualization.rollout import (
    ActionCurveView,
    HandPathView,
    ModelViewFilm,
    RunLabel,
    SceneCamera,
    TaskFilm,
    WorldModelActionFilm,
)
from Halo_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Halo_VLA.visualization.rollout.replan import Replan
from Halo_VLA.visualization.showcase.film_writer import FilmWriter
from Halo_VLA.visualization.showcase.frame_sampler import sample_frames_and_depth
from Halo_VLA.visualization.showcase.image_conversion import to_rgb
from Halo_VLA.visualization.showcase.prediction import ShowcasePrediction
from Halo_VLA.visualization.showcase.prediction_collector import PredictionCollector
from Halo_VLA.visualization.showcase.quadrant_film import BatchQuadrantFilm
from Halo_VLA.visualization.text_generation import generate_text
from Halo_VLA.visualization.vlm_ppo.quadrant_film import QuadrantFilm

def _default_device() -> torch.device:
    """Resolve the best available compute device (CUDA, ROCm, MPS, or CPU)."""
    return resolve_device("auto")


class EpochVisualizer:
    """Renders the three default per-epoch GIFs: quadrant, rollout_model_view, rollout_task."""

    def __init__(
        self,
        gif_width: int = 860,
        rollout_steps: int = 150,
        max_new_tokens: int = 16,
        generate_text: bool = True,
        sim_task: str = "transfer",
        sim_num_tasks: int = 50,
        prediction_horizon_seconds: float = 3.0,
        history_horizon_seconds: float = 1.0,
        num_sample_frames: int = 3,
        sim_cameras: tuple[str, ...] = ("overhead_cam",),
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
        self.sim_cameras = tuple(sim_cameras) if sim_cameras else ("overhead_cam",)
        self.gripper_init_offset = (
            float(gripper_init_offset[0]),
            float(gripper_init_offset[1]),
            float(gripper_init_offset[2]),
        )
        self._baseline_recording: EpisodeRecording | None = None
        self.last_episode_frames: list[np.ndarray] = []
        self.last_episode_instruction: str = ""
        self.last_dataset_episode_frames: list[np.ndarray] = []
        self.last_dataset_instruction: str = ""

    @staticmethod
    def _aloha_hands_fn(env: BimanualEnv):
        qadr = env.left.qadr + env.right.qadr
        scratch = mujoco.MjData(env.model)

        def _hands(joints: np.ndarray) -> list[HandPose]:
            scratch.qpos[qadr] = np.concatenate([joints[:6], joints[7:13]])
            mujoco.mj_kinematics(env.model, scratch)
            poses = []
            for side, g_idx in (("left", 6), ("right", 13)):
                closed, opened = env.model.actuator(f"{side}/gripper").ctrlrange
                opening = float(np.clip((joints[g_idx] - closed) / (opened - closed), 0.0, 1.0))
                pos = scratch.site(f"{side}/gripper").xpos.copy()
                poses.append(HandPose(side, pos, opening))
            return poses

        return _hands

    @staticmethod
    def _normalise_mujoco_frames(frames: list[np.ndarray], model, device: torch.device) -> torch.Tensor:
        """Convert MuJoCo RGB frames ``list[[H, W, 3]]`` to normalised ``[1, T, 3, S, S]`` tensor."""
        cfg = getattr(model, "config", None)
        img_size = int(getattr(cfg, "img_size", 224))
        mean = torch.tensor(getattr(cfg, "img_mean", (0.485, 0.456, 0.406)), device=device).view(1, 1, 3, 1, 1)
        std = torch.tensor(getattr(cfg, "img_std", (0.229, 0.224, 0.225)), device=device).view(1, 1, 3, 1, 1)
        arr = torch.from_numpy(np.stack(frames, axis=0)).to(device=device, dtype=torch.float32) / 255.0
        arr = arr.permute(0, 3, 1, 2)  # [T, 3, H, W]
        if arr.shape[-2:] != (img_size, img_size):
            arr = F.interpolate(arr, size=(img_size, img_size), mode="bilinear", align_corners=False)
        return (arr.unsqueeze(0) - mean) / std

    @staticmethod
    def _encode_aloha_state(
        raw_state: np.ndarray | list[np.ndarray], model, device: torch.device
    ) -> torch.Tensor:
        """Pack one or more MuJoCo 14-DoF states into ``[1, K, state_dim]`` using ``EmbodimentSlots``."""
        state_dim = int(getattr(getattr(model, "config", None), "state_dim", 14))
        if isinstance(raw_state, (list, tuple)):
            seq = [np.asarray(s, dtype=np.float32) for s in raw_state]
        else:
            arr = np.asarray(raw_state, dtype=np.float32)
            seq = [arr] if arr.ndim == 1 else list(arr)
        if not seq:
            return torch.zeros((1, 1, state_dim), device=device, dtype=torch.float32)
        encoded = np.stack([EmbodimentSlots.pack(s, "aloha", state_dim) for s in seq], axis=0)
        return torch.from_numpy(encoded).to(device=device, dtype=torch.float32).unsqueeze(0)

    def _query_model_on_scene(
        self,
        model,
        tokenizer,
        scene_frames: list[np.ndarray],
        raw_state: np.ndarray | list[np.ndarray],
        instruction: str,
        device: torch.device,
        *,
        amp_dtype: torch.dtype | None = None,
        cameras: tuple[str, ...] | None = None,
        frames_per_camera: int | None = None,
        action_dim_mask: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[list[np.ndarray] | None, list[np.ndarray] | None, str | None, np.ndarray | None]:
        """Run ``model`` on scene frames for separate future RGB, future depth, language, and actions."""
        if model is None or tokenizer is None or not scene_frames:
            return None, None, None, None
        was_training = model.training
        model.eval()
        imagined, imagined_depth, reply, chunk = None, None, None, None
        try:
            n_hist = max(1, int(frames_per_camera or self.num_sample_frames))
            if cameras is not None and len(cameras) > 1:
                ctx_frames = list(scene_frames)
            else:
                ctx_frames = list(scene_frames)[-n_hist:]
                while len(ctx_frames) < n_hist:
                    ctx_frames = [ctx_frames[0], *ctx_frames]
            images = self._normalise_mujoco_frames(ctx_frames, model, device)
            im_mask = torch.ones((1, images.size(1)), device=device, dtype=torch.long)
            if isinstance(raw_state, (list, tuple)):
                ctx_states = list(raw_state)[-n_hist:]
                while ctx_states and len(ctx_states) < n_hist:
                    ctx_states = [ctx_states[0], *ctx_states]
            else:
                ctx_states = [raw_state]
            st = self._encode_aloha_state(ctx_states, model, device)

            from Halo_VLA.core.prompts import get_prompt_template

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

            # Generate the text step plan FIRST so simulation_bc conditioning matches training.
            if self.generate_text:
                text_prompt = tpl.build_generation_prompt(
                    system_prompt=system_prompt,
                    user_body=user_body,
                    assistant_prefix_tokens="",
                )
                enc_txt = tokenizer(text_prompt, return_tensors="pt", add_special_tokens=False).to(device)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    text_out, _ = generate_text(
                        model, tokenizer, images, enc_txt["input_ids"], enc_txt["attention_mask"], st,
                        max_new_tokens=self.max_new_tokens, device=device,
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
                system_prompt=system_prompt,
                user_body=user_body,
                assistant_prefix_tokens=assistant_prefix,
            )
            enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
            with torch.no_grad(), torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                _, act_h, ctx, queries = model(
                    images=images,
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    states=st,
                    image_mask=im_mask,
                )
                vp = getattr(model, "meanflow_visual_predictor", None)
                if vp is not None and ctx is not None:
                    rgb_fut, depth_fut = sample_frames_and_depth(
                        vp,
                        ctx,
                        last_observed_frame(images, im_mask),
                        num_frames=model.config.num_visual_predict_frames,
                        queries=queries,
                        action_hiddens=act_h,
                    )
                    imagined = [to_rgb(f) for f in rgb_fut[0]]
                    if depth_fut is not None:
                        imagined_depth = [to_rgb(f) for f in depth_fut[0]]
                elif vp is not None and vp.targets.has_depth and hasattr(model, "predict_n_depth_futures"):
                    depth_out = model.predict_n_depth_futures(
                        images,
                        visual_context_emb=ctx,
                        num_frames=model.config.num_visual_predict_frames,
                        world_video_query_hiddens=queries,
                        image_mask=im_mask,
                        action_hiddens=act_h,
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
                            pad = torch.zeros(target_dim - raw_m.numel(), device=device, dtype=torch.float32)
                            raw_m = torch.cat([raw_m, pad], dim=0)
                        act_mask_t = raw_m[:target_dim]
                    else:
                        act_mask_t = EmbodimentSlots.mask("aloha", int(model.action_dim)).to(device)
                    pred = model.sample_actions(act_h, action_dim_mask=act_mask_t)
                    if pred is not None:
                        chunk = pred[0, 0].float().cpu().numpy()
        except Exception:
            logger.exception("model scene query failed; skipping future frames for this step")
        finally:
            model.train(was_training)
        return imagined, imagined_depth, reply, chunk

    def _build_recording(
        self,
        model,
        tokenizer,
        batch: dict | None,
        device: torch.device,
        model_name: str,
        *,
        amp_dtype: torch.dtype | None = None,
        stage_label: str = "PRETRAIN",
        step_with_model: bool | None = None,
    ) -> tuple[EpisodeRecording, BimanualEnv]:
        instruction = "Grasp the orange bar with both ALOHA arms and move it cleanly to the goal stand."
        scene_cfg = SceneConfig()
        decoded_prompt = ""
        if batch is not None and "input_ids" in batch and tokenizer is not None:
            decoded_prompt = tokenizer.decode(batch["input_ids"][0], skip_special_tokens=True)

        if self.sim_task == "multi_task":
            from Halo_VLA.simulation.tasks import SimTaskSuite

            suite = SimTaskSuite.subset(max(1, min(100, int(self.sim_num_tasks))))
            matched = next((t for t in suite if t.instruction in decoded_prompt), suite[0])
            scene_cfg = matched.scene
            instruction = matched.instruction
        elif self.sim_task == "hurdle_transfer" or "hurdle" in decoded_prompt.lower() or "barrier" in decoded_prompt.lower():
            scene_cfg = SceneConfig(hurdle_height=0.16)
            instruction = (
                "Grasp the orange bar with both ALOHA arms, lift it cleanly over the central hurdle, "
                "and place it on the goal stand."
            )
        env = BimanualEnv(scene_cfg, EnvConfig())
        env.reset(np.random.default_rng(42))
        env.apply_gripper_offset(self.gripper_init_offset)
        renderer = mujoco.Renderer(env.model, 224, 224)
        ctrl_lo = env.model.actuator_ctrlrange[:, 0]
        ctrl_hi = env.model.actuator_ctrlrange[:, 1]
        # Visualizations always reflect the checkpoint; never fall back to a scripted expert.
        del step_with_model

        cfg = getattr(model, "config", None)
        sim_fps = max(1, int(round(1.0 / max(1e-6, float(getattr(getattr(env, "config", None), "policy_dt", 0.1))))))
        pred_h = float(getattr(cfg, "prediction_horizon_seconds", None) or self.prediction_horizon_seconds)
        hist_h = float(getattr(cfg, "history_horizon_seconds", None) or self.history_horizon_seconds)
        n_hist = max(1, int(getattr(cfg, "num_sample_frames", None) or self.num_sample_frames))
        n_pred = max(1, int(getattr(cfg, "num_visual_predict_frames", 6) or 6))
        chunk_len = max(1, int(getattr(cfg, "action_chunk_size", 16) or 16))
        sampler = HorizonWindowSampler(
            fps=float(sim_fps),
            prediction_horizon_seconds=pred_h,
            history_horizon_seconds=hist_h,
            num_sample_frames=n_hist,
            num_predict_frames=n_pred,
            action_horizon=chunk_len,
        )
        active_cams = (
            self.sim_cameras
            if int(getattr(cfg, "num_cameras", 1) or 1) == len(self.sim_cameras)
            else ("overhead_cam",)
        )
        cam_buffers: dict[str, list[np.ndarray]] = {c: [] for c in active_cams}
        replan_period = min(6, max(1, sampler.round_half_up(pred_h * sim_fps)))
        dt_steps = sampler.pred_frames / max(1, chunk_len)

        frames, positions, states, ctrl_cmds = [], [], [], []
        active_chunk: np.ndarray | None = None
        active_chunk_start = 0
        replan_records: list[tuple[int, list[np.ndarray], list[np.ndarray] | None, list[np.ndarray] | None, str | None, np.ndarray | None]] = []
        replan_steps = set(range(0, self.rollout_steps, replan_period))
        try:
            for t in range(self.rollout_steps):
                for cname in active_cams:
                    renderer.update_scene(env.data, camera=cname)
                    cam_buffers[cname].append(renderer.render().copy())
                frames.append(cam_buffers.get("overhead_cam", cam_buffers[active_cams[0]])[-1])
                positions.append(env.data.qpos.copy())
                st_now = np.concatenate(
                    [
                        env.data.qpos[env.left.qadr],
                        [env.data.ctrl[env.left.grip]],
                        env.data.qpos[env.right.qadr],
                        [env.data.ctrl[env.right.grip]],
                    ]
                ).astype(np.float32)
                states.append(st_now)

                if t in replan_steps:
                    hist_idx = sampler.history_indices(t, len(frames))
                    query_imgs = [cam_buffers[cname][i] for cname in active_cams for i in hist_idx]
                    query_states = [states[i] for i in hist_idx]
                    imagined, imagined_depth, reply, pred_chunk = self._query_model_on_scene(
                        model,
                        tokenizer,
                        query_imgs,
                        query_states,
                        instruction,
                        device,
                        amp_dtype=amp_dtype,
                        cameras=active_cams if len(active_cams) > 1 else None,
                        frames_per_camera=n_hist,
                    )
                    aloha_chunk = None
                    ctrl_traj = None
                    if pred_chunk is not None and pred_chunk.shape[-1] >= 14:
                        start, stop = EmbodimentSlots.slice_for("aloha", int(pred_chunk.shape[-1]))
                        aloha_chunk = np.clip(pred_chunk[:, start:stop], -1.0, 1.0)
                        active_chunk = aloha_chunk
                        active_chunk_start = t
                        ctrl_traj = np.clip(
                            env.data.ctrl[:][None, :] + np.cumsum(aloha_chunk * env.action_scale[None, :] * float(dt_steps), axis=0),
                            ctrl_lo,
                            ctrl_hi,
                        ).astype(np.float32)
                    overhead_hist = [frames[i] for i in hist_idx]
                    replan_records.append((t, overhead_hist, imagined, imagined_depth, reply, ctrl_traj))

                if active_chunk is not None:
                    chunk_pos = (t - active_chunk_start) / max(dt_steps, 1e-6)
                    c_idx = int(chunk_pos)
                    if c_idx < len(active_chunk):
                        delta_cmd = active_chunk[c_idx]
                        cmd = np.clip(env.data.ctrl[:] + delta_cmd * env.action_scale, ctrl_lo, ctrl_hi)
                    else:
                        cmd = np.clip(env.data.ctrl[:], ctrl_lo, ctrl_hi)
                else:
                    # Model produced no action for this step: hold the current joints.
                    cmd = np.clip(env.data.ctrl[:], ctrl_lo, ctrl_hi)
                ctrl_cmds.append(np.asarray(cmd, dtype=np.float32))
                env.data.ctrl[:] = cmd
                for _ in range(env.substeps):
                    mujoco.mj_step(env.model, env.data)
        finally:
            renderer.close()

        ctrl_arr = np.stack(ctrl_cmds, axis=0)
        replans: list[Replan] = []
        for step_idx, hist, imagined, imagined_depth, reply, pred_chunk in replan_records:
            fut_idx = sampler.future_indices(step_idx, len(frames), num_frames=n_pred)
            fut = imagined or [frames[i] for i in fut_idx]
            replans.append(
                Replan(
                    step=step_idx,
                    history=hist[:n_hist],
                    future=fut[:n_pred],
                    reply=reply or f"{model_name}: step {step_idx}/{max(len(frames) - 1, 1)}",
                    chunk=pred_chunk if pred_chunk is not None else ctrl_arr[: min(chunk_len, len(ctrl_arr))],
                    future_depth=(imagined_depth or [])[:n_pred],
                )
            )
        rec = EpisodeRecording(
            task="carry_bar",
            instruction=instruction,
            success=bool(env.is_success()),
            frames=frames,
            positions=positions,
            states=states,
            replans=replans,
            # Populate the "expert" field with the policy's own commands so fallback
            # paths remain self-contained when no scripted dataset episode is attached.
            expert=ctrl_arr,
        )
        if stage_label.upper() != "INIT":
            self.last_episode_frames = list(frames)
            self.last_episode_instruction = instruction
        return rec, env

    def capture_baseline(
        self,
        *,
        model=None,
        tokenizer=None,
        batch: dict | None = None,
        device: torch.device | str | None = None,
        model_name: str = "HALE-WAM",
        amp_dtype: torch.dtype | None = None,
        rollout_steps: int | None = None,
    ) -> None:
        """Capture the Epoch 0 (initial weights) rollout so every epoch compares against init."""
        dev = torch.device(device) if device is not None else _default_device()
        saved_steps = self.rollout_steps
        if rollout_steps is not None:
            self.rollout_steps = rollout_steps
        try:
            rec, _ = self._build_recording(
                model,
                tokenizer,
                batch,
                dev,
                model_name,
                amp_dtype=amp_dtype,
                stage_label="INIT",
                step_with_model=True,
            )
            self._baseline_recording = rec
        except Exception as exc:
            logger.warning("skipping Epoch 0 baseline rollout capture ({})", exc)
        finally:
            self.rollout_steps = saved_steps

    def render_rollouts(
        self,
        out_dir: Path,
        *,
        model=None,
        tokenizer=None,
        batch: dict | None = None,
        device: torch.device | str | None = None,
        model_name: str = "HALE-WAM",
        rollout_task: bool = True,
        rollout_model_view: bool = True,
        world_model_action: bool = True,
        epoch: int | None = None,
        amp_dtype: torch.dtype | None = None,
        stage_label: str = "PRETRAIN",
        step_with_model: bool = True,   # visualizations always reflect the checkpoint
    ) -> list[Path]:
        """Render ``rollout_model_view.gif``, ``world_model_action.gif``, and ``rollout_task.gif`` into ``out_dir``."""
        written: list[Path] = []
        if not (rollout_task or rollout_model_view or world_model_action):
            return written
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dev = torch.device(device) if device is not None else _default_device()
        try:
            rec, env = self._build_recording(
                model,
                tokenizer,
                batch,
                dev,
                model_name,
                amp_dtype=amp_dtype,
                stage_label=stage_label,
                step_with_model=step_with_model,
            )
        except Exception as exc:
            logger.warning("skipping MuJoCo rollout visualizations ({})", exc)
            return written

        label = RunLabel("MuJoCo · ALOHA 2", model_name)
        writer = FilmWriter(gif_width=self.gif_width, video=False)
        full_writer = FilmWriter(gif_width=None, video=False)
        sim_fps = max(1, int(round(1.0 / max(1e-6, float(getattr(getattr(env, "config", None), "policy_dt", 0.1))))))
        cfg_m = getattr(model, "config", None)
        pred_h = float(getattr(cfg_m, "prediction_horizon_seconds", None) or self.prediction_horizon_seconds)
        hist_h = float(getattr(cfg_m, "history_horizon_seconds", None) or self.history_horizon_seconds)
        if rollout_model_view:
            hand_view = HandPathView(rec, env.model, env.data, self._aloha_hands_fn(env))
            mv_path = out_dir / "rollout_model_view"
            writer.save(
                ModelViewFilm(
                    rec,
                    hand_view,
                    label,
                    fps=sim_fps,
                    history_horizon_seconds=hist_h,
                    prediction_horizon_seconds=pred_h,
                ).frames(every=2),
                mv_path,
            )
            written.append(mv_path.with_suffix(".gif"))
        if world_model_action and rec.replans:
            wm_path = out_dir / "world_model_action"
            FilmWriter(gif_width=max(self.gif_width, 1280), video=False).save(
                WorldModelActionFilm(
                    rec,
                    label,
                    fps=sim_fps,
                    truth_label="simulator ground truth",
                    history_horizon_seconds=hist_h,
                    prediction_horizon_seconds=pred_h,
                ).frames(every=2),
                wm_path,
            )
            written.append(wm_path.with_suffix(".gif"))
        if rollout_task:
            cam = SceneCamera(env.model, env.data, ["overhead_cam", "teleoperator_pov"])
            try:
                stage_up = stage_label.upper()
                stage_slug = stage_label.strip().lower().replace(" ", "_")
                ep_tag = f"EPOCH {epoch}" if epoch is not None else "CURRENT"
                after_path = out_dir / f"rollout_after_{stage_slug}"
                full_writer.save(
                    TaskFilm(
                        rec,
                        cam,
                        label,
                        single_title=f"AFTER {stage_up} · {ep_tag}",
                        single_badge_fill=(37, 99, 235),
                        header_title=f"After {stage_label.title()} · Policy Rollout",
                    ).frames(every=2),
                    after_path,
                )
                written.append(after_path.with_suffix(".gif"))
                if self._baseline_recording is not None:
                    before_path = out_dir / f"rollout_before_{stage_slug}"
                    full_writer.save(
                        TaskFilm(
                            self._baseline_recording,
                            cam,
                            label,
                            single_title=f"BEFORE {stage_up} · INIT",
                            single_badge_fill=(100, 116, 139),
                            header_title=f"Before {stage_label.title()} · Initial Policy Rollout",
                        ).frames(every=2),
                        before_path,
                    )
                    written.append(before_path.with_suffix(".gif"))
                    task_path = out_dir / "rollout_task"
                    writer.save(
                        TaskFilm(
                            rec,
                            cam,
                            label,
                            before_recording=self._baseline_recording,
                            before_title=f"BEFORE {stage_up} · INIT",
                            after_title=f"AFTER {stage_up} · {ep_tag}",
                            header_title=f"{stage_label.title()} Baseline vs. Policy Rollout",
                        ).frames(every=2),
                        task_path,
                    )
                    written.append(task_path.with_suffix(".gif"))
            finally:
                cam.close()
        return written

    @torch.no_grad()
    def render_dataset_model_view(
        self,
        out_dir: Path,
        dataset_obj,
        *,
        model=None,
        tokenizer=None,
        batch: dict | None = None,
        device: torch.device | str | None = None,
        model_name: str = "HALE-WAM",
        amp_dtype: torch.dtype | None = None,
        dataset_label: str = "",
        max_frames: int = 120,
        rollout_model_view: bool = True,
        world_model_action: bool = True,
    ) -> list[Path]:
        """Render ``rollout_model_view.gif`` and ``world_model_action.gif`` on a real dataset episode."""
        if not (rollout_model_view or world_model_action):
            return []
        ep = None
        sample_fn = getattr(dataset_obj, "sample_episode", None)
        if sample_fn is not None:
            try:
                ep = sample_fn(max_frames=max_frames)
            except Exception as exc:
                logger.warning("dataset.sample_episode() failed ({}); falling back to batch", exc)

        if ep is None and batch is not None and "images" in batch:
            cfg = getattr(model, "config", None)
            mean = torch.tensor(getattr(cfg, "img_mean", (0.485, 0.456, 0.406)), dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor(getattr(cfg, "img_std", (0.229, 0.224, 0.225)), dtype=torch.float32).view(1, 3, 1, 1)
            seq = batch["images"][0].detach().cpu().float()
            num_cams_b = max(1, int(getattr(cfg, "num_cameras", 1) or 1))
            if num_cams_b > 1 and seq.size(0) >= num_cams_b and seq.size(0) % num_cams_b == 0:
                seq = seq[: seq.size(0) // num_cams_b]  # primary overhead camera history only
            if "future_frames" in batch and batch["future_frames"] is not None:
                fut = batch["future_frames"][0].detach().cpu().float()
                if fut.ndim == 4 and fut.shape[-2:] == seq.shape[-2:]:
                    seq = torch.cat([seq, fut], dim=0)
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
            ep = {
                "frames": frames,
                "states": states_arr,
                "actions": actions_arr,
                "instruction": instr or f"Trained dataset sample ({dataset_label})",
                "task": dataset_label or "dataset",
                "dataset_label": dataset_label or "dataset",
                "fps": 10,
            }

        if not ep or not ep.get("frames"):
            return []

        frames = list(ep["frames"])
        depth_frames = list(ep.get("depth_frames") or [])
        batch_gt_depth: list[np.ndarray] = []
        if not depth_frames and batch is not None and batch.get("future_geometry") is not None:
            from Halo_VLA.visualization.showcase.depth_display import depth_to_display

            cfg_d = getattr(model, "config", None)
            mean_d = tuple(getattr(cfg_d, "img_mean", (0.485, 0.456, 0.406)))
            std_d = tuple(getattr(cfg_d, "img_std", (0.229, 0.224, 0.225)))
            geom = batch["future_geometry"][0, :, :1].detach().float().cpu()
            for f_idx in range(geom.size(0)):
                batch_gt_depth.append(to_rgb(depth_to_display(geom[f_idx : f_idx + 1], mean_d, std_d)[0]))
        states_arr = np.asarray(ep["states"], dtype=np.float32)
        actions_arr = np.asarray(ep["actions"], dtype=np.float32)
        ctrl_14 = ep.get("ctrl_14")
        act_scale = ep.get("action_scale")
        instruction = str(ep.get("instruction") or f"Dataset episode ({dataset_label})")
        task_name = str(ep.get("task") or dataset_label or "dataset")
        ds_label = str(ep.get("dataset_label") or dataset_label or task_name)
        fps = max(1, int(ep.get("fps", 15)))

        self.last_dataset_episode_frames = list(frames)
        self.last_dataset_instruction = instruction

        dev = torch.device(device) if device is not None else _default_device()
        cfg_m = getattr(model, "config", None)
        pred_h = float(getattr(cfg_m, "prediction_horizon_seconds", None) or self.prediction_horizon_seconds)
        hist_h = float(getattr(cfg_m, "history_horizon_seconds", None) or self.history_horizon_seconds)
        n_hist = max(1, int(getattr(cfg_m, "num_sample_frames", None) or self.num_sample_frames))
        n_pred = max(1, int(getattr(cfg_m, "num_visual_predict_frames", 6) or 6))
        chunk_len = max(1, int(getattr(cfg_m, "action_chunk_size", 16) or 16))
        act_dim = int(actions_arr.shape[1]) if actions_arr.ndim == 2 and actions_arr.size > 0 else int(getattr(cfg_m, "action_dim", 14) or 14)
        sampler = HorizonWindowSampler(
            fps=float(fps),
            prediction_horizon_seconds=pred_h,
            history_horizon_seconds=hist_h,
            num_sample_frames=n_hist,
            num_predict_frames=n_pred,
            action_horizon=chunk_len,
        )
        act_mask = ep.get("action_dim_mask")
        if act_mask is None and batch is not None and "action_dim_mask" in batch and batch["action_dim_mask"] is not None:
            act_mask = batch["action_dim_mask"][0].detach().cpu().numpy()
        replan_period = max(1, sampler.round_half_up(pred_h * fps))
        replan_steps = list(range(0, len(frames), replan_period))
        dt_steps = sampler.pred_frames / max(1, chunk_len)
        replans: list[Replan] = []
        for step_idx in replan_steps:
            hist_idx = sampler.history_indices(step_idx, len(frames))
            hist = [frames[i] for i in hist_idx]
            st_idx = [min(i, max(len(states_arr) - 1, 0)) for i in hist_idx]
            st_hist = (
                states_arr[st_idx]
                if len(states_arr) > 0
                else np.zeros((n_hist, states_arr.shape[-1] if states_arr.ndim == 2 else 36), dtype=np.float32)
            )
            imagined, imagined_depth, reply, pred_chunk = (None, None, None, None)
            if model is not None and tokenizer is not None:
                imagined, imagined_depth, reply, pred_chunk = self._query_model_on_scene(
                    model,
                    tokenizer,
                    hist,
                    list(st_hist),
                    instruction,
                    dev,
                    amp_dtype=amp_dtype,
                    frames_per_camera=n_hist,
                    action_dim_mask=act_mask,
                )
            fut_idx = sampler.future_indices(step_idx, len(frames), num_frames=n_pred)
            gt_fut = [frames[i] for i in fut_idx]
            gt_fut_depth = [depth_frames[i] for i in fut_idx] if depth_frames else list(batch_gt_depth)
            fut = imagined or gt_fut
            if ctrl_14 is not None and len(ctrl_14) > 0:
                gt_chunk, _ = SimulationBCDataset.compute_gt_chunk(
                    np.asarray(ctrl_14, dtype=np.float32),
                    np.asarray(act_scale, dtype=np.float32) if act_scale is not None else None,
                    step_idx,
                    dt_steps,
                    chunk_len,
                    act_dim,
                )
            elif len(actions_arr) > 0:
                gt_chunk, _ = sampler.interpolate_actions(actions_arr, step_idx)
            else:
                gt_chunk = np.zeros((chunk_len, act_dim), dtype=np.float32)

            if pred_chunk is not None:
                chunk = pred_chunk
            else:
                chunk = gt_chunk.copy()
            replans.append(
                Replan(
                    step=step_idx,
                    history=hist[:n_hist],
                    future=fut[:n_pred],
                    reply=reply or f"{model_name}: step {step_idx}/{max(len(frames) - 1, 1)}",
                    chunk=chunk,
                    future_depth=(imagined_depth or [])[:n_pred],
                    gt_chunk=gt_chunk,
                    gt_future=gt_fut[:n_pred],
                    gt_future_depth=gt_fut_depth[:n_pred],
                    state_history=st_hist,
                )
            )

        rec = EpisodeRecording(
            task=task_name,
            instruction=instruction,
            success=None,
            frames=frames,
            positions=[np.zeros(1, dtype=np.float32) for _ in frames],
            states=list(states_arr) if len(states_arr) == len(frames) else [states_arr[0] for _ in frames],
            replans=replans,
            expert=actions_arr,
        )
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        written: list[Path] = []
        writer = FilmWriter(gif_width=max(self.gif_width, 1280), video=False)
        if rollout_model_view:
            mv_path = out_dir / "rollout_model_view"
            writer.save(
                ModelViewFilm(
                    rec,
                    ActionCurveView(
                        rec,
                        fps=fps,
                        prediction_horizon_seconds=pred_h,
                        history_horizon_seconds=hist_h,
                        action_dim_mask=act_mask,
                    ),
                    RunLabel(ds_label, model_name),
                    fps=fps,
                    truth_label="ground truth (dataset)",
                    gt_legend="● ground truth (dataset)",
                    history_horizon_seconds=hist_h,
                    prediction_horizon_seconds=pred_h,
                ).frames(every=2),
                mv_path,
            )
            written.append(mv_path.with_suffix(".gif"))
        if world_model_action and rec.replans:
            wm_path = out_dir / "world_model_action"
            writer.save(
                WorldModelActionFilm(
                    rec,
                    RunLabel(ds_label, model_name),
                    fps=fps,
                    truth_label="ground truth (dataset)",
                    history_horizon_seconds=hist_h,
                    prediction_horizon_seconds=pred_h,
                    action_dim_mask=act_mask,
                ).frames(every=2),
                wm_path,
            )
            written.append(wm_path.with_suffix(".gif"))
        return written

    @torch.no_grad()
    def render_epoch(
        self,
        output_dir: Path,
        epoch: int,
        global_step: int,
        *,
        model=None,
        tokenizer=None,
        batch: dict | None = None,
        device: torch.device | str | None = None,   # ← was "cpu"
        pace: float = 1.0,
        diffusion_steps: int | None = None,
        quadrant: bool = True,
        rollout_model_view: bool = True,
        world_model_action: bool = True,
        rollout_task: bool = True,
        attention_rollout: bool = True,
        amp_dtype: torch.dtype | None = None,
        stage_label: str = "PRETRAIN",
        dataset: str = "",
        train_dataset=None,
    ) -> list[Path]:
        """Render ``quadrant.gif``, ``rollout_model_view.gif``, ``world_model_action.gif``, ``rollout_task.gif``, and ``attention_rollout.gif``."""
        folder = Path(output_dir) / f"vis_epoch{epoch}"
        folder.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        #dev = torch.device(device)
        dev = torch.device(device) if device is not None else _default_device()
        if quadrant and model is not None and tokenizer is not None and batch is not None and "images" in batch:
            was_training = model.training
            model.eval()
            try:
                with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    moment = PredictionCollector(model, tokenizer, dev, generate_text=self.generate_text).collect(
                        batch, 0, f"epoch {epoch} · step {global_step:,}", diffusion_steps
                    )
                qfilm = BatchQuadrantFilm(moment, pace, dataset=dataset)
                q_path = folder / "quadrant"
                FilmWriter(self.gif_width, video=False).save(qfilm.frames(), q_path)
                written.append(q_path.with_suffix(".gif"))
            except Exception as exc:
                logger.warning("epoch quadrant visualization failed ({})", exc)
            finally:
                model.train(was_training)

        model_name = getattr(getattr(model, "config", None), "llm_backbone", None) or "HALE-WAM"
        sim_model_view = rollout_model_view
        sim_world_action = world_model_action
        if (rollout_model_view or world_model_action) and train_dataset is not None:
            ds_written = self.render_dataset_model_view(
                folder,
                train_dataset,
                model=model,
                tokenizer=tokenizer,
                batch=batch,
                device=dev,
                model_name=model_name,
                amp_dtype=amp_dtype,
                dataset_label=dataset,
                rollout_model_view=rollout_model_view,
                world_model_action=world_model_action,
            )
            if ds_written:
                written.extend(ds_written)
                sim_model_view = False
                sim_world_action = False

        written.extend(
            self.render_rollouts(
                folder,
                model=model,
                tokenizer=tokenizer,
                batch=batch,
                device=dev,
                model_name=model_name,
                rollout_task=rollout_task,
                rollout_model_view=sim_model_view,
                world_model_action=sim_world_action,
                epoch=epoch,
                amp_dtype=amp_dtype,
                stage_label=stage_label,
            )
        )
        if attention_rollout and model is not None:
            try:
                from Halo_VLA.visualization.attention_rollout_video import AttentionRolloutVideo

                use_inference_rollout = bool(self.last_episode_frames) and (
                    stage_label.upper() != "PRETRAIN" or str(dataset).startswith("simulation")
                )
                attn_frames = (
                    self.last_episode_frames
                    if use_inference_rollout
                    else (self.last_dataset_episode_frames or self.last_episode_frames or None)
                )
                attn_instruction = (
                    self.last_episode_instruction
                    if use_inference_rollout
                    else (self.last_dataset_instruction or self.last_episode_instruction or None)
                )
                attn_path = AttentionRolloutVideo().render(
                    folder,
                    model=model,
                    tokenizer=tokenizer,
                    batch=batch,
                    device=dev,
                    stage_label=stage_label,
                    dataset=dataset,
                    amp_dtype=amp_dtype,
                    episode_frames=attn_frames,
                    instruction=attn_instruction,
                )
                if attn_path is not None and attn_path.is_file():
                    written.append(attn_path)
            except Exception as exc:
                logger.warning("epoch AttentionRolloutVideo failed ({})", exc)

        # Post-training diagnostic WebP figures styled to match the project page.
        written.extend(
            self._render_diagnostics(
                folder,
                Path(output_dir),
                model=model,
                batch=batch,
                device=dev,
                epoch=epoch,
                amp_dtype=amp_dtype,
            )
        )

        # Keep top-level copies pointing to the latest epoch's default GIFs (+ mp4 when written).
        root_out = Path(output_dir)
        for path in written:
            dst = root_out / path.name
            if dst != path:
                dst.write_bytes(path.read_bytes())
            mp4 = path.with_suffix(".mp4")
            if mp4.is_file():
                mp4_dst = root_out / mp4.name
                if mp4_dst != mp4:
                    mp4_dst.write_bytes(mp4.read_bytes())
        if written:
            logger.info("epoch {} visualizations -> {}", epoch, ", ".join(map(str, written)))
        return written

    def _render_diagnostics(
        self,
        folder: Path,
        root_out: Path,
        *,
        model: torch.nn.Module | None,
        batch: dict | None,
        device: torch.device,
        epoch: int,
        amp_dtype: torch.dtype | None = None,
    ) -> list[Path]:
        """Render project-page-themed diagnostic WebP plots (fail-soft, RNG-safe)."""
        from Halo_VLA.visualization.loss_share_plot import LossSharePlot

        paths: list[Path] = []
        log_path = root_out / "train.log"
        if log_path.is_file():
            try:
                plot_path = LossSharePlot().render(folder, log_path, title=f"Epoch {epoch} Training Losses")
                if plot_path is not None and plot_path.is_file():
                    paths.append(plot_path)
            except Exception as exc:
                logger.warning("LossSharePlot failed ({})", exc)

        if model is None or batch is None or "future_frames" not in batch:
            return paths
        predictor = getattr(model, "meanflow_visual_predictor", None)
        if predictor is None or not getattr(predictor.targets, "has_rgb", True):
            return paths
        try:
            paths.extend(
                self._render_world_model_diagnostics(
                    folder, model, predictor, batch, device=device, epoch=epoch, amp_dtype=amp_dtype
                )
            )
        except Exception as exc:
            logger.warning("world-model diagnostic WebP plots failed ({})", exc)
        return paths

    def _render_world_model_diagnostics(
        self,
        folder: Path,
        model: torch.nn.Module,
        predictor: torch.nn.Module,
        batch: dict,
        *,
        device: torch.device,
        epoch: int,
        amp_dtype: torch.dtype | None,
    ) -> list[Path]:
        """Run RNG-isolated, eval-mode NFE sweep and error plots using unnormalized RGB."""
        from Halo_VLA.visualization.horizon_error_plot import HorizonErrorPlot
        from Halo_VLA.visualization.nfe_sweep_plot import NfeSweepPlot
        from Halo_VLA.visualization.prediction_error_strip import PredictionErrorStrip

        cfg = getattr(model, "config", None)
        mean = torch.tensor(getattr(cfg, "img_mean", (0.485, 0.456, 0.406))).view(1, 1, 3, 1, 1)
        std = torch.tensor(getattr(cfg, "img_std", (0.229, 0.224, 0.225))).view(1, 1, 3, 1, 1)
        present_norm = last_observed_frame(batch["images"][:1], batch.get("image_mask")).to(device)
        gt_norm = batch["future_frames"][:1].detach().float().cpu()
        gt_rgb = (gt_norm * std + mean).clamp(0.0, 1.0)
        present_rgb = (present_norm.detach().float().cpu().unsqueeze(1) * std + mean).clamp(0.0, 1.0)[0, 0]
        n_frames = int(gt_rgb.size(1))
        dt_seconds = float(self.prediction_horizon_seconds) / max(1, n_frames)
        raw_alpha = getattr(cfg, "world_model_motion_loss_alpha", None)
        alpha = float(4.0 if raw_alpha is None else raw_alpha)
        tau = float(getattr(cfg, "world_model_motion_loss_tau", 0.15) or 0.15)
        height, width = int(gt_rgb.size(-2)), int(gt_rgb.size(-1))

        was_training = model.training
        model.eval()
        samples_nfe: dict[int, torch.Tensor] = {}
        pred_rgb: torch.Tensor | None = None
        pred_depth: torch.Tensor | None = None
        gt_depth: torch.Tensor | None = None
        valid_mask: torch.Tensor | None = None
        fork_devices = [device] if device.type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=fork_devices), torch.no_grad():
                images_b = batch["images"][:1].to(device)
                input_ids_b = batch["input_ids"][:1].to(device)
                attn_mask_b = batch["attention_mask"][:1].to(device)
                states_b = batch["states"][:1].to(device)
                img_mask_b = batch["image_mask"][:1].to(device) if batch.get("image_mask") is not None else None
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    _, action_hiddens, visual_context_emb, world_video_query_hiddens = model(
                        images=images_b,
                        input_ids=input_ids_b,
                        attention_mask=attn_mask_b,
                        states=states_b,
                        image_mask=img_mask_b,
                    )
                for nfe in (1, 2, 4, 8):
                    torch.manual_seed(0)
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        pred_norm = predictor.predict_future_frames(
                            height,
                            width,
                            visual_context_emb,
                            num_frames=n_frames,
                            num_steps=nfe,
                            world_video_query_hiddens=world_video_query_hiddens,
                            present_frame=present_norm,
                            action_hiddens=action_hiddens,
                        )
                    rgb = (pred_norm[:1, :, :3].detach().float().cpu() * std + mean).clamp(0.0, 1.0)
                    samples_nfe[nfe] = rgb[0, 0]
                    if nfe == 8:
                        pred_rgb = rgb
                        if getattr(predictor.targets, "has_depth", False) and "future_geometry" in batch:
                            d_slice = predictor.targets.slice("depth")
                            pred_depth = pred_norm[:1, :, d_slice].detach().float().cpu()
                            gt_depth = batch["future_geometry"][:1, :n_frames, :1].detach().float().cpu()
                            if batch.get("future_valid") is not None:
                                valid_mask = batch["future_valid"][:1, :n_frames].detach().float().cpu()
        finally:
            model.train(was_training)

        written: list[Path] = []
        if pred_rgb is not None:
            written.append(
                HorizonErrorPlot().render(
                    folder,
                    pred_rgb,
                    gt_rgb,
                    pred_depth=pred_depth,
                    gt_depth=gt_depth,
                    valid_mask=valid_mask,
                    dt_seconds=dt_seconds,
                    title=f"Epoch {epoch} Error vs. Horizon",
                )
            )
            written.append(PredictionErrorStrip().render(folder, present_rgb, pred_rgb, gt_rgb, alpha=alpha, tau=tau, dt_seconds=dt_seconds, title=f"Epoch {epoch} Error & Motion Mask"))
        if samples_nfe:
            written.append(NfeSweepPlot().render(folder, samples_nfe, gt_rgb[0, 0], title=f"Epoch {epoch} MeanFlow NFE Sweep"))
        return written

    @staticmethod
    @torch.no_grad()
    def _rollout_bimanual(
        actor: torch.nn.Module,
        scene_cfg: SceneConfig,
        env_cfg: EnvConfig,
        seed: int,
        max_steps: int | None,
        *,
        camera: str = "overhead_cam",
    ) -> dict:
        """Roll out ``actor`` once in ``BimanualEnv`` and capture frames, lifts, scores, and actions."""
        was_training = actor.training
        actor.eval()
        actor_device = next(actor.parameters()).device
        env = BimanualEnv(scene_cfg, env_cfg)
        obs = env.reset(np.random.default_rng(seed))
        renderer = mujoco.Renderer(env.model, 224, 224)

        start_bar_z = float(env.data.qpos[env.bar_qadr + 2])
        start_y = float(scene_cfg.start_y)
        goal_y = float(scene_cfg.start_y + scene_cfg.shift)
        goal_span = max(abs(goal_y - start_y), 1e-4)

        limit = max_steps or env_cfg.max_steps
        frames, positions, states, ctrl_cmds, actor_cmds, lifts, scores = [], [], [], [], [], [], []
        success = False
        try:
            for t in range(limit):
                renderer.update_scene(env.data, camera=camera)
                frames.append(renderer.render().copy())
                positions.append(env.data.qpos.copy())
                states.append(
                    np.concatenate(
                        [
                            env.data.qpos[env.left.qadr],
                            [env.data.ctrl[env.left.grip]],
                            env.data.qpos[env.right.qadr],
                            [env.data.ctrl[env.right.grip]],
                        ]
                    ).astype(np.float32)
                )
                bar_y = float(env.data.qpos[env.bar_qadr + 1])
                bar_z = float(env.data.qpos[env.bar_qadr + 2])
                lifts.append(bar_z - start_bar_z)
                progress = float(np.clip(1.0 - abs(bar_y - goal_y) / goal_span, 0.0, 1.0))
                scores.append(1.0 if env.is_success() else progress)
                ctrl_cmds.append(env.data.ctrl.astype(np.float32).copy())
                obs_t = torch.from_numpy(obs).float().unsqueeze(0).to(actor_device)
                action = actor(obs_t)[0].detach().cpu().numpy()
                actor_cmds.append(action.astype(np.float32))
                obs, _, terminated, truncated = env.step(action)
                if env.is_success():
                    success = True
                if terminated or truncated:
                    break
        finally:
            actor.train(was_training)
            renderer.close()

        return {
            "env": env,
            "frames": frames,
            "positions": positions,
            "states": states,
            "ctrl": np.stack(ctrl_cmds, axis=0),
            "expert": np.stack(actor_cmds, axis=0),   # no scripted expert
            "lifts": np.asarray(lifts, dtype=np.float32),
            "scores": np.asarray(scores, dtype=np.float32),
            "success": success,
        }

    @torch.no_grad()
    def render_bimanual_actor(
        self,
        out_dir: str | Path,
        actor: torch.nn.Module,
        scene_cfg: SceneConfig,
        env_cfg: EnvConfig,
        *,
        bc_actor: torch.nn.Module | None = None,
        seed: int = 10000,
        max_steps: int | None = None,
        model_name: str = "HALE-WAM PPO",
        every: int = 4,
        before_title: str = "BEFORE RL · BEHAVIOR CLONING",
        after_title: str = "AFTER RL · PPO",
        header_title: str | None = None,
    ) -> list[Path]:
        """Roll out a bimanual Actor in MuJoCo and write all 3 default GIFs."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        rl_roll = self._rollout_bimanual(actor, scene_cfg, env_cfg, seed, max_steps, camera="overhead_cam")
        env = rl_roll["env"]
        frames = rl_roll["frames"]
        ctrl_arr = rl_roll["ctrl"]
        expert_arr = rl_roll["expert"]
        success = rl_roll["success"]

        replans: list[Replan] = []
        stride = 16
        for start in range(0, len(frames), stride):
            ctx_lo = max(0, start - 2)
            history = frames[ctx_lo : start + 1]
            fut_hi = min(len(frames), start + 6)
            future = frames[start + 1 : fut_hi] or [frames[-1]]
            chunk = ctrl_arr[start : start + stride]
            reply = f"{model_name}: step {start}/{len(frames)} (success={success})"
            replans.append(Replan(step=start, history=history, future=future, reply=reply, chunk=chunk))

        default_instr = (
            "Grasp the orange bar with both ALOHA arms, lift it cleanly over the central hurdle, and place it on the goal stand."
            if getattr(scene_cfg, "hurdle_height", 0.0) > 0.0
            else "Grasp the orange bar with both ALOHA arms and move it cleanly to the goal stand."
        )
        rec = EpisodeRecording(
            task="hurdle_transfer" if getattr(scene_cfg, "hurdle_height", 0.0) > 0.0 else "carry_bar",
            instruction=default_instr,
            success=success,
            frames=frames,
            positions=rl_roll["positions"],
            states=rl_roll["states"],
            replans=replans,
            expert=expert_arr,
        )

        writer = FilmWriter(gif_width=self.gif_width, video=False)
        q_path = out_path / "quadrant.gif"
        before_rec: EpisodeRecording | None = None
        if bc_actor is not None:
            bc_roll = self._rollout_bimanual(bc_actor, scene_cfg, env_cfg, seed, max_steps, camera="teleoperator_pov")
            rl_side = self._rollout_bimanual(actor, scene_cfg, env_cfg, seed, max_steps, camera="teleoperator_pov")
            before_rec = EpisodeRecording(
                task="carry_bar",
                instruction=rec.instruction,
                success=bc_roll["success"],
                frames=bc_roll["frames"],
                positions=bc_roll["positions"],
                states=bc_roll["states"],
                replans=replans,
                expert=expert_arr,
            )
            for fname, roll in (("before.npz", bc_roll), ("after.npz", rl_side)):
                steps = np.arange(0, len(roll["frames"]), max(every, 1))
                np.savez_compressed(
                    out_path / fname,
                    frames=np.asarray([roll["frames"][i] for i in steps], dtype=np.uint8),
                    scores=roll["scores"][steps],
                    lifts=roll["lifts"],
                    score_steps=steps,
                    positions=np.asarray(roll["positions"], dtype=np.float32),
                    ctrl=np.asarray(roll["ctrl"], dtype=np.float32),
                )
            (out_path / "results.json").write_text(
                json.dumps(
                    {
                        "config": {
                            "task": {"instruction": rec.instruction},
                            "judge": {"name": "goal_progress", "model_id": "BC -> RL PPO"},
                        },
                        "before": {
                            "judge_score": float(bc_roll["scores"][-1]),
                            "max_lift": float(bc_roll["lifts"].max()),
                            "success_rate": float(bc_roll["success"]),
                        },
                        "after": {
                            "judge_score": float(rl_side["scores"][-1]),
                            "max_lift": float(rl_side["lifts"].max()),
                            "success_rate": float(rl_side["success"]),
                        },
                    },
                    indent=1,
                )
            )
            QuadrantFilm().render(out_path, q_path)
            written = [q_path]
        else:
            mid = min(max(len(frames) // 3, 2), max(len(frames) - 1, 0))
            ctx_frames = frames[max(0, mid - 2) : mid + 1]
            fut_frames = frames[mid + 1 : min(len(frames), mid + 6)] or [frames[-1]]
            pred = ShowcasePrediction(
                instruction=rec.instruction,
                context=ctx_frames,
                future=fut_frames,
                sampling=[[f] for f in fut_frames],
                state=rl_roll["states"][mid],
                true_actions=expert_arr[mid : mid + stride],
                predicted_actions=ctrl_arr[mid : mid + stride],
                footnote=f"{model_name} · seed {seed} · {'solved' if success else 'rollout'}",
                predicted_answer=f"Completed in {len(frames)} steps (success={success}).",
                seconds=round(mid * env.config.policy_dt, 1),
            )
            writer.save(BatchQuadrantFilm(pred, pace=1.0).frames(), q_path.with_suffix(""))
            written = [q_path]

        label = RunLabel("MuJoCo · ALOHA 2", model_name)
        hand_view = HandPathView(rec, env.model, env.data, self._aloha_hands_fn(env))
        mv_path = out_path / "rollout_model_view"
        writer.save(ModelViewFilm(rec, hand_view, label).frames(every=every), mv_path)
        written.append(mv_path.with_suffix(".gif"))

        cam = SceneCamera(env.model, env.data, ["overhead_cam", "teleoperator_pov"])
        full_writer = FilmWriter(gif_width=None, video=False)
        try:
            after_path = out_path / "rollout_after"
            full_writer.save(
                TaskFilm(
                    rec,
                    cam,
                    label,
                    single_title=after_title,
                    single_badge_fill=(37, 99, 235),
                    header_title=header_title,
                ).frames(every=every),
                after_path,
            )
            written.append(after_path.with_suffix(".gif"))
            if before_rec is not None:
                before_path = out_path / "rollout_before"
                full_writer.save(
                    TaskFilm(
                        before_rec,
                        cam,
                        label,
                        single_title=before_title,
                        single_badge_fill=(100, 116, 139),
                        header_title=header_title,
                    ).frames(every=every),
                    before_path,
                )
                written.append(before_path.with_suffix(".gif"))
            task_path = out_path / "rollout_task"
            writer.save(
                TaskFilm(
                    rec,
                    cam,
                    label,
                    before_recording=before_rec,
                    before_title=before_title,
                    after_title=after_title,
                    header_title=header_title,
                ).frames(every=every),
                task_path,
            )
            written.append(task_path.with_suffix(".gif"))
        finally:
            cam.close()

        logger.info("bimanual visualizations -> {}", ", ".join(map(str, written)))
        return written

    @staticmethod
    def _load_rl_vis_model(
        out_path: Path,
        config,
        instruction: str,
        state_dim: int,
        device: torch.device,
    ):
        """Optionally load the stage's ``HaloVLM`` (+ post-RL ``FlowActor`` weights) for visualization."""
        trunk_cfg = getattr(config, "trunk", None)
        if trunk_cfg is None:
            return None, None, None
        vla_cfg_path = getattr(trunk_cfg, "vla_config", None)
        if vla_cfg_path and Path(str(vla_cfg_path)).is_file():
            ckpt_candidate = out_path / "halo_vla_best.pt"
            if not ckpt_candidate.is_file() and getattr(config, "init_from", None):
                ckpt_candidate = Path(str(config.init_from))
            if not ckpt_candidate.is_file():
                return None, None, None
            from Halo_VLA.nn.models.halo_vla import HaloVLM
            from Halo_VLA.training.model_factory import ModelFactory
            from Halo_VLA.training.train_arg_parser import parse_args
            from Halo_VLA.training.checkpoint_loader import CheckpointLoader
            from Halo_VLA.training.warm_start_loader import WarmStartLoader

            args = parse_args(["--config", str(vla_cfg_path)])
            model_cfg = ModelFactory(args).config()
            model_cfg.gradient_checkpointing = False
            if getattr(trunk_cfg, "llm_lora_r", None) is not None:
                model_cfg.llm_lora_r = int(trunk_cfg.llm_lora_r)
            if getattr(trunk_cfg, "llm_lora_alpha", None) is not None:
                model_cfg.llm_lora_alpha = int(trunk_cfg.llm_lora_alpha)
            vis_model = HaloVLM(model_cfg)
            WarmStartLoader.warm_start_optional(vis_model, ckpt_candidate, config=model_cfg)
            init_ckpt = getattr(config, "init_from", None)
            if init_ckpt and Path(str(init_ckpt)).is_file() and Path(str(init_ckpt)).resolve() != ckpt_candidate.resolve():
                ckpt_payload = CheckpointLoader.load(str(ckpt_candidate), map_location="cpu")
                ckpt_sd = ckpt_payload.get("model_state_dict", {}) if isinstance(ckpt_payload, dict) else {}
                has_wm = any(k.startswith("meanflow_visual_predictor.") for k in ckpt_sd)
                if not has_wm:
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
            algo_cfg = getattr(config, algo, None)
            rl_ckpt = getattr(algo_cfg, "checkpoint", None)
            if rl_ckpt and Path(str(rl_ckpt)).is_file():
                payload = CheckpointLoader.load(str(rl_ckpt), map_location="cpu")
                actor_sd = payload.get("actor") if isinstance(payload, dict) else None
                if isinstance(actor_sd, dict):
                    fd_sd = {
                        k[len("flow_decoder.") :]: v
                        for k, v in actor_sd.items()
                        if k.startswith("flow_decoder.")
                    }
                    if fd_sd and hasattr(vis_model, "flow_matching_action_decoder"):
                        vis_model.flow_matching_action_decoder.load_state_dict(fd_sd, strict=False)

            tok = getattr(getattr(vis_model, "language", None), "tokenizer", None)
            if tok is None:
                tok = getattr(getattr(vis_model, "vlm", None), "tokenizer", None)
            amp_dtype = (
                torch.bfloat16
                if (device.type == "cuda" and torch.cuda.is_bf16_supported())
                else None
            )
            return vis_model.to(device).eval(), tok, amp_dtype

        # Lightweight pico/trunk fallback when HF tokenizer is available.
        tok_name = getattr(trunk_cfg, "tokenizer", None)
        if not tok_name:
            return None, None, None
        from Halo_VLA.rl.policy.hale_trunk import HaleTrunk

        trunk = HaleTrunk(trunk_cfg, state_dim, instruction=instruction)
        ckpt_candidate = out_path / "halo_vla_best.pt"
        if ckpt_candidate.is_file():
            from Halo_VLA.training.warm_start_loader import WarmStartLoader

            WarmStartLoader.warm_start_optional(trunk.vlm, ckpt_candidate, config=trunk.model_config)
        tok = getattr(getattr(trunk.vlm, "language", None), "tokenizer", None)
        return trunk.vlm.to(device).eval(), tok, None

    def render_vlm_ppo_rollouts(
        self,
        out_dir: str | Path,
        config,
        *,
        model_name: str = "HALE-WAM PPO",
        every: int = 3,
    ) -> list[Path]:
        """Render ``rollout_model_view.gif``, ``world_model_action.gif``, ``rollout_task.gif``, and ``attention_rollout.gif``."""
        out_path = Path(out_dir)
        before_npz, after_npz = out_path / "before.npz", out_path / "after.npz"
        if not (before_npz.is_file() and after_npz.is_file()):
            if self._baseline_recording is None:
                self.capture_baseline(model_name=model_name, rollout_steps=min(20, self.rollout_steps))
            return self.render_rollouts(out_path, model_name=model_name)
        with np.load(before_npz) as bdata, np.load(after_npz) as adata:
            if "positions" not in bdata.files or "positions" not in adata.files:
                if self._baseline_recording is None:
                    self.capture_baseline(model_name=model_name, rollout_steps=min(20, self.rollout_steps))
                return self.render_rollouts(out_path, model_name=model_name)
            b_pos = list(bdata["positions"])
            a_pos = list(adata["positions"])
            b_lifts = bdata["lifts"]
            a_lifts = adata["lifts"]
            a_ctrl = list(adata["ctrl"]) if "ctrl" in adata.files else None
            a_act = np.asarray(adata["actions"], dtype=np.float32) if "actions" in adata.files else None
            a_exp_act = (
                np.asarray(adata["expert_actions"], dtype=np.float32)
                if "expert_actions" in adata.files
                else None
            )

        task_cfg = getattr(config, "task", TaskConfig())
        success_h = float(getattr(task_cfg, "success_height", 0.06))
        instruction = getattr(task_cfg, "instruction", "Lift the orange bar.")
        task_kind = getattr(task_cfg, "kind", "lift")
        scene_cfg = getattr(config, "scene", SceneConfig())
        env_cfg = getattr(config, "env", EnvConfig())

        task = MANIPULATION_TASKS.get(task_kind)(scene_cfg, env_cfg, task_cfg)
        renderer = mujoco.Renderer(task.model, 224, 224)
        mean_cfg = (0.485, 0.456, 0.406)
        std_cfg = (0.229, 0.224, 0.225)
        b_frames, b_states, b_cmds = [], [], []
        a_frames, a_depth_frames, a_states, a_cmds = [], [], [], []
        dev = torch.device(getattr(config, "device", "auto") if getattr(config, "device", "auto") != "auto" else _default_device())
        vis_model, vis_tok, amp_dtype = (None, None, None)
        try:
            vis_model, vis_tok, amp_dtype = self._load_rl_vis_model(
                out_path, config, instruction, task.state_dim, dev
            )
        except Exception as exc:
            logger.debug("RL world-model loader skipped ({})", exc)

        cfg_m = getattr(vis_model, "config", None)
        num_cams = max(1, int(getattr(cfg_m, "num_cameras", 1) or 1))
        cam_names = (
            ("overhead_cam", "wrist_cam_left", "wrist_cam_right")[:num_cams]
            if num_cams > 1
            else (task.camera_names[0],)
        )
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
                mean_t = torch.tensor(mean_cfg).view(3, 1, 1)
                std_t = torch.tensor(std_cfg).view(3, 1, 1)
                d_rgb = (((d_disp * std_t + mean_t).clamp(0.0, 1.0).permute(1, 2, 0).numpy()) * 255.0).round().astype(np.uint8)
                a_depth_frames.append(d_rgb)

                a_states.append(task.arm_state())
                if a_ctrl is not None and idx < len(a_ctrl):
                    a_cmds.append(a_ctrl[idx])
                elif a_act is not None and idx < len(a_act):
                    a_cmds.append(a_act[idx])
                else:
                    a_cmds.append(np.zeros_like(task.data.ctrl))
        finally:
            renderer.close()

        try:
            sim_fps = max(
                1,
                int(round(1.0 / max(1e-6, float(getattr(getattr(task, "env", None), "config", env_cfg).policy_dt)))),
            )
            pred_h = float(getattr(cfg_m, "prediction_horizon_seconds", None) or self.prediction_horizon_seconds)
            hist_h = float(getattr(cfg_m, "history_horizon_seconds", None) or self.history_horizon_seconds)
            n_hist = max(1, int(getattr(cfg_m, "num_sample_frames", None) or self.num_sample_frames))
            n_pred = max(1, int(getattr(cfg_m, "num_visual_predict_frames", 6) or 6))
            chunk_len = 16
            sampler = HorizonWindowSampler(
                fps=float(sim_fps),
                prediction_horizon_seconds=pred_h,
                history_horizon_seconds=hist_h,
                num_sample_frames=n_hist,
                num_predict_frames=n_pred,
                action_horizon=chunk_len,
            )
            replan_period = min(6, max(1, sampler.round_half_up(pred_h * sim_fps)))
            b_hist_idx = sampler.history_indices(0, len(b_frames)) if b_frames else []
            b_fut_idx = sampler.future_indices(0, len(b_frames), num_frames=n_pred) if b_frames else []

            b_cmd_arr = np.stack(b_cmds, axis=0) if b_cmds else np.zeros((1, task.model.nu), dtype=np.float32)
            a_cmd_arr = np.stack(a_cmds, axis=0)
            b_gt_chunk = (
                sampler.interpolate_actions(a_exp_act, 0)[0]
                if (a_exp_act is not None and len(a_exp_act) > 0)
                else b_cmd_arr[: min(chunk_len, len(b_cmd_arr))]
            )
            b_replans = [
                Replan(
                    step=0,
                    history=[b_frames[i] for i in b_hist_idx],
                    future=[b_frames[i] for i in b_fut_idx],
                    reply=f"{model_name}: baseline rollout",
                    chunk=b_cmd_arr[: min(chunk_len, len(b_cmd_arr))],
                    gt_chunk=b_gt_chunk,
                    gt_future=[b_frames[i] for i in b_fut_idx],
                )
            ] if b_frames else []

            replan_steps = list(range(0, max(1, len(a_frames)), replan_period)) if a_frames else []
            replans: list[Replan] = []
            for step_idx in replan_steps:
                a_hist_idx = sampler.history_indices(step_idx, len(a_frames))
                a_fut_idx = sampler.future_indices(step_idx, len(a_frames), num_frames=n_pred)
                st_hist = np.stack([a_states[i] for i in a_hist_idx], axis=0)

                imagined, imagined_depth, reply, model_chunk = (None, None, None, None)
                if vis_model is not None and vis_tok is not None:
                    q_imgs = [cam_buffers[cname][i] for cname in cam_names for i in a_hist_idx]
                    imagined, imagined_depth, reply, model_chunk = self._query_model_on_scene(
                        vis_model,
                        vis_tok,
                        q_imgs,
                        list(st_hist),
                        instruction,
                        dev,
                        amp_dtype=amp_dtype,
                        cameras=cam_names if len(cam_names) > 1 else None,
                        frames_per_camera=n_hist,
                    )

                if a_act is not None and len(a_act) > 0:
                    pred_c, _ = sampler.interpolate_actions(a_act, step_idx)
                elif model_chunk is not None and model_chunk.shape[-1] >= 14:
                    s, e = EmbodimentSlots.slice_for("aloha", int(model_chunk.shape[-1]))
                    pred_c = model_chunk[:, s:e]
                else:
                    pred_c = a_cmd_arr[step_idx : step_idx + chunk_len]

                if a_exp_act is not None and len(a_exp_act) > 0:
                    gt_c, _ = sampler.interpolate_actions(a_exp_act, step_idx)
                else:
                    gt_c = pred_c.copy()

                gt_fut = [a_frames[i] for i in a_fut_idx]
                gt_fut_d = [a_depth_frames[i] for i in a_fut_idx] if a_depth_frames else []
                replans.append(
                    Replan(
                        step=step_idx,
                        history=[a_frames[i] for i in a_hist_idx],
                        future=(imagined or gt_fut)[:n_pred],
                        reply=reply or f"{model_name}: {task_kind} step {step_idx}",
                        chunk=pred_c,
                        future_depth=(imagined_depth or [])[:n_pred],
                        gt_chunk=gt_c,
                        gt_future=gt_fut[:n_pred],
                        gt_future_depth=gt_fut_d[:n_pred],
                        state_history=st_hist,
                    )
                )

            after_rec = EpisodeRecording(
                task=task_kind,
                instruction=instruction,
                success=bool(len(a_lifts) and a_lifts[-1] >= success_h),
                frames=a_frames,
                positions=a_pos,
                states=a_states,
                replans=replans,
                expert=a_exp_act if a_exp_act is not None else a_cmd_arr,
            )
            before_rec = EpisodeRecording(
                task=task_kind,
                instruction=instruction,
                success=bool(len(b_lifts) and b_lifts[-1] >= success_h),
                frames=b_frames,
                positions=b_pos,
                states=b_states,
                replans=b_replans,
                expert=a_exp_act if a_exp_act is not None else b_cmd_arr,
            )

            writer = FilmWriter(gif_width=max(self.gif_width, 1280), video=False)
            label = RunLabel("MuJoCo · ALOHA 2", model_name)
            written: list[Path] = []
            act_mask = EmbodimentSlots.mask("aloha", after_rec.replans[0].chunk.shape[-1]).numpy() if replans else None
            mv_path = out_path / "rollout_model_view"
            writer.save(
                ModelViewFilm(
                    after_rec,
                    ActionCurveView(
                        after_rec,
                        fps=sim_fps,
                        prediction_horizon_seconds=pred_h,
                        history_horizon_seconds=hist_h,
                        action_dim_mask=act_mask,
                    ),
                    label,
                    fps=sim_fps,
                    truth_label="simulator ground truth",
                    gt_legend="● ground truth (scripted expert)",
                    history_horizon_seconds=hist_h,
                    prediction_horizon_seconds=pred_h,
                ).frames(every=every),
                mv_path,
            )
            written.append(mv_path.with_suffix(".gif"))

            wm_path = out_path / "world_model_action"
            writer.save(
                WorldModelActionFilm(
                    after_rec,
                    label,
                    fps=sim_fps,
                    truth_label="simulator ground truth",
                    history_horizon_seconds=hist_h,
                    prediction_horizon_seconds=pred_h,
                    action_dim_mask=act_mask,
                ).frames(every=every),
                wm_path,
            )
            written.append(wm_path.with_suffix(".gif"))

            cam = SceneCamera(task.model, task.data, task.camera_names)
            full_writer = FilmWriter(gif_width=None, video=False)
            try:
                task_path = out_path / "rollout_task"
                algo = getattr(config, "algorithm", "ppo").upper()
                has_bc = bool(getattr(config, "bc_warm_start", False))
                before_title = "BEFORE RL · BEHAVIOR CLONING" if has_bc else "BEFORE RL · INIT"
                after_title = f"AFTER RL · {algo}"
                before_rl_path = out_path / "rollout_before_rl"
                full_writer.save(
                    TaskFilm(
                        before_rec,
                        cam,
                        label,
                        single_title=before_title,
                        single_badge_fill=(100, 116, 139),
                        header_title="Before RL · Baseline Policy Rollout",
                    ).frames(every=every),
                    before_rl_path,
                )
                written.append(before_rl_path.with_suffix(".gif"))
                after_rl_path = out_path / "rollout_after_rl"
                full_writer.save(
                    TaskFilm(
                        after_rec,
                        cam,
                        label,
                        single_title=after_title,
                        single_badge_fill=(37, 99, 235),
                        header_title=f"After RL {algo} · Policy Rollout",
                    ).frames(every=every),
                    after_rl_path,
                )
                written.append(after_rl_path.with_suffix(".gif"))
                FilmWriter(gif_width=self.gif_width, video=False).save(
                    TaskFilm(
                        after_rec,
                        cam,
                        label,
                        before_recording=before_rec,
                        before_title=before_title,
                        after_title=after_title,
                        header_title="Behavior Cloning vs. After RL PPO" if has_bc else f"Initial Policy vs. After RL {algo}",
                    ).frames(every=every),
                    task_path,
                )
                written.append(task_path.with_suffix(".gif"))
            finally:
                cam.close()

            if a_frames:
                try:
                    from Halo_VLA.visualization.rollout.stage_progression_film import StageProgressionFilm

                    StageProgressionFilm.record_stage(out_path, "after_rl", a_frames)
                    StageProgressionFilm.compose_for_experiment(out_path)
                except Exception as exc:
                    logger.warning("RL StageProgressionFilm refresh skipped ({})", exc)

            if vis_model is not None and a_frames:
                try:
                    from Halo_VLA.visualization.attention_rollout_video import AttentionRolloutVideo

                    attn_path = AttentionRolloutVideo().render(
                        out_path,
                        model=vis_model,
                        tokenizer=vis_tok,
                        device=dev,
                        stage_label=getattr(config, "algorithm", "ppo").upper(),
                        dataset=f"simulation ({task_kind})",
                        amp_dtype=amp_dtype,
                        episode_frames=a_frames,
                        instruction=instruction,
                    )
                    if attn_path is not None and attn_path.is_file():
                        written.append(attn_path)
                except Exception as exc:
                    logger.warning("RL AttentionRolloutVideo failed ({})", exc)
            return written
        finally:
            if vis_model is not None:
                del vis_model
                empty_cache(str(dev))
