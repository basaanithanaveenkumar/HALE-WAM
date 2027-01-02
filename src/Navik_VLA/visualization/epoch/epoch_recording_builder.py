"""Builds closed-loop MuJoCo episode recordings for per-epoch rollout films."""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from Navik_VLA.data.datasets.embodiment_slots import EmbodimentSlots
from Navik_VLA.data.datasets.horizon_sampler import HorizonWindowSampler
from Navik_VLA.evaluation.rollout.hand_pose import HandPose
from Navik_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Navik_VLA.simulation.config.env_config import EnvConfig
from Navik_VLA.simulation.config.scene_config import SceneConfig
from Navik_VLA.simulation.robots.bimanual_panda_env import BimanualPandaEnv
from Navik_VLA.simulation.tasks.roboeval_task_suite import RoboEvalTaskSuite
from Navik_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Navik_VLA.visualization.rollout.replan import Replan


class EpochRecordingBuilder:
    """Executes a closed-loop ALOHA or BimanualPanda rollout as an :class:`EpisodeRecording`."""

    @staticmethod
    def panda_hands_fn(env: BimanualPandaEnv):
        """Return a kinematics callable mapping 16-DoF Panda joint vectors to HandPoses."""
        qadr = env._arm_qadr
        scratch = mujoco.MjData(env.model)

        def _hands(joints: np.ndarray) -> list[HandPose]:
            vec = np.asarray(joints, dtype=np.float64)
            if vec.size >= 16:
                scratch.qpos[qadr] = vec[:16]
            mujoco.mj_kinematics(env.model, scratch)
            poses = []
            for side, g_idx in (("left", 7), ("right", 15)):
                opening = float(np.clip(vec[g_idx] / 0.04, 0.0, 1.0)) if vec.size > g_idx else 1.0
                hand_pos = scratch.xpos[int(env.model.body(f"{side}/hand").id)].copy()
                poses.append(HandPose(side, hand_pos, opening))
            return poses

        return _hands

    @staticmethod
    def aloha_hands_fn(env: BimanualEnv):
        """Return a kinematics callable mapping 14-DoF joint vectors to left/right HandPoses."""
        qadr = env.left.qadr + env.right.qadr
        scratch = mujoco.MjData(env.model)

        def _hands(joints: np.ndarray) -> list[HandPose]:
            scratch.qpos[qadr] = np.concatenate([joints[:6], joints[7:13]])
            mujoco.mj_kinematics(env.model, scratch)
            poses = []
            for side, g_idx in (("left", 6), ("right", 13)):
                closed, opened = env.model.actuator(f"{side}/gripper").ctrlrange
                opening = float(np.clip((joints[g_idx] - closed) / (opened - closed), 0.0, 1.0))
                poses.append(HandPose(side, scratch.site(f"{side}/gripper").xpos.copy(), opening))
            return poses

        return _hands

    @staticmethod
    def _select_task(sim_task: str, sim_num_tasks: int, batch: dict | None, tokenizer) -> tuple[SceneConfig, str]:
        instruction = "Grasp the orange bar with both ALOHA arms and move it cleanly to the goal stand."
        scene_cfg = SceneConfig()
        decoded_prompt = ""
        if batch is not None and "input_ids" in batch and tokenizer is not None:
            decoded_prompt = tokenizer.decode(batch["input_ids"][0], skip_special_tokens=True)
        if sim_task == "multi_task":
            from Navik_VLA.simulation.tasks import SimTaskSuite

            suite = SimTaskSuite.subset(max(1, min(100, int(sim_num_tasks))))
            matched = next((t for t in suite if t.instruction in decoded_prompt), suite[0])
            return matched.scene, matched.instruction
        if sim_task == "hurdle_transfer" or "hurdle" in decoded_prompt.lower() or "barrier" in decoded_prompt.lower():
            return (
                SceneConfig(hurdle_height=0.16),
                "Grasp the orange bar with both ALOHA arms, lift it cleanly over the central hurdle, "
                "and place it on the goal stand.",
            )
        return scene_cfg, instruction

    @classmethod
    def _build_panda(
        cls,
        *,
        query_fn,
        model,
        tokenizer,
        device: torch.device,
        model_name: str,
        sim_task: str,
        sim_cameras: tuple[str, ...],
        rollout_steps: int,
        prediction_horizon_seconds: float,
        history_horizon_seconds: float,
        num_sample_frames: int,
        amp_dtype: torch.dtype | None = None,
    ) -> tuple[EpisodeRecording, BimanualPandaEnv]:
        """Run one closed-loop 16-DoF ``BimanualPandaEnv`` episode."""
        spec = RoboEvalTaskSuite.get_spec(sim_task)
        instruction = spec.default_instruction
        env = BimanualPandaEnv(
            task_family=sim_task,
            max_steps=rollout_steps,
            policy_dt=0.05,
            success_height=spec.success_height,
        )
        env.reset(np.random.default_rng(42))
        renderer = mujoco.Renderer(env.model, 224, 224)
        cfg = getattr(model, "config", None)
        sim_fps = max(1, int(round(1.0 / max(1e-6, env.policy_dt))))
        pred_h = float(getattr(cfg, "prediction_horizon_seconds", None) or prediction_horizon_seconds)
        hist_h = float(getattr(cfg, "history_horizon_seconds", None) or history_horizon_seconds)
        n_hist = max(1, int(getattr(cfg, "num_sample_frames", None) or num_sample_frames))
        n_pred = max(1, int(getattr(cfg, "num_visual_predict_frames", 6) or 6))
        chunk_len = max(1, int(getattr(cfg, "action_chunk_size", 16) or 16))
        sampler = HorizonWindowSampler(
            fps=float(sim_fps), prediction_horizon_seconds=pred_h, history_horizon_seconds=hist_h,
            num_sample_frames=n_hist, num_predict_frames=n_pred, action_horizon=chunk_len,
        )
        default_cams = ("head", "left/wrist", "right/wrist")
        valid_cams = tuple(c for c in sim_cameras if c in ("head", "left/wrist", "right/wrist", "front", "external"))
        active_cams = valid_cams if (valid_cams and int(getattr(cfg, "num_cameras", 1) or 1) == len(valid_cams)) else (default_cams[0],)
        cam_buffers: dict[str, list[np.ndarray]] = {c: [] for c in active_cams}
        replan_period = min(6, max(1, sampler.round_half_up(pred_h * sim_fps)))
        dt_steps = sampler.pred_frames / max(1, chunk_len)
        act_mask_panda = EmbodimentSlots.mask("bimanual_panda", int(getattr(cfg, "action_dim", 70) or 70)).numpy()

        frames, positions, states, ctrl_cmds, replan_records = [], [], [], [], []
        active_chunk: np.ndarray | None = None
        active_chunk_start = 0
        replan_steps = set(range(0, rollout_steps, replan_period))
        try:
            for t in range(rollout_steps):
                for cname in active_cams:
                    renderer.update_scene(env.data, camera=cname)
                    cam_buffers[cname].append(renderer.render().copy())
                frames.append(cam_buffers.get("head", cam_buffers[active_cams[0]])[-1])
                positions.append(env.data.qpos.copy())
                states.append(env.data.qpos[env._arm_qadr].astype(np.float32).copy())
                if t in replan_steps:
                    hist_idx = sampler.history_indices(t, len(frames))
                    query_imgs = [cam_buffers[cname][i] for cname in active_cams for i in hist_idx]
                    imagined, imagined_depth, reply, pred_chunk = query_fn(
                        model, tokenizer, query_imgs, [states[i] for i in hist_idx], instruction, device,
                        amp_dtype=amp_dtype, cameras=active_cams if len(active_cams) > 1 else None,
                        frames_per_camera=n_hist, action_dim_mask=act_mask_panda,
                    )
                    ctrl_traj = None
                    if pred_chunk is not None and pred_chunk.shape[-1] >= 16:
                        start, stop = EmbodimentSlots.slice_for("bimanual_panda", int(pred_chunk.shape[-1]))
                        active_chunk = np.clip(pred_chunk[:, start:stop], -1.0, 1.0)
                        active_chunk_start = t
                        ctrl_traj = np.clip(
                            env.data.ctrl[: env.ACT_DIM][None, :] + np.cumsum(active_chunk * env.action_scale[None, :] * float(dt_steps), axis=0),
                            env.ctrl_lo, env.ctrl_hi,
                        ).astype(np.float32)
                    replan_records.append((t, [frames[i] for i in hist_idx], imagined, imagined_depth, reply, ctrl_traj))
                if active_chunk is not None:
                    c_idx = int((t - active_chunk_start) / max(dt_steps, 1e-6))
                    act_16 = active_chunk[c_idx] if c_idx < len(active_chunk) else np.zeros(env.ACT_DIM, dtype=np.float32)
                else:
                    act_16 = np.zeros(env.ACT_DIM, dtype=np.float32)
                ctrl_cmds.append(env.data.ctrl[: env.ACT_DIM].astype(np.float32).copy())
                env.step(act_16)
        finally:
            renderer.close()

        ctrl_arr = np.stack(ctrl_cmds, axis=0)
        replans = [
            Replan(
                step=step_idx,
                history=hist[:n_hist],
                future=(imagined or [frames[i] for i in sampler.future_indices(step_idx, len(frames), num_frames=n_pred)])[:n_pred],
                reply=reply or f"{model_name}: step {step_idx}/{max(len(frames) - 1, 1)}",
                chunk=pred_chunk if pred_chunk is not None else ctrl_arr[: min(chunk_len, len(ctrl_arr))],
                future_depth=(imagined_depth or [])[:n_pred],
            )
            for step_idx, hist, imagined, imagined_depth, reply, pred_chunk in replan_records
        ]
        return (
            EpisodeRecording(
                task=sim_task, instruction=instruction, success=bool(env.is_success()),
                frames=frames, positions=positions, states=states, replans=replans, expert=ctrl_arr,
            ),
            env,
        )

    @classmethod
    def build(
        cls,
        *,
        query_fn,
        model,
        tokenizer,
        batch: dict | None,
        device: torch.device,
        model_name: str,
        sim_task: str,
        sim_num_tasks: int,
        sim_cameras: tuple[str, ...],
        rollout_steps: int,
        prediction_horizon_seconds: float,
        history_horizon_seconds: float,
        num_sample_frames: int,
        gripper_init_offset: tuple[float, float, float],
        amp_dtype: torch.dtype | None = None,
        step_with_model: bool | None = None,
    ) -> tuple[EpisodeRecording, BimanualEnv | BimanualPandaEnv]:
        """Run one closed-loop MuJoCo episode and return ``(recording, env)``."""
        del step_with_model  # visualizations always reflect the checkpoint
        if sim_task in RoboEvalTaskSuite.SPECS:
            return cls._build_panda(
                query_fn=query_fn, model=model, tokenizer=tokenizer, device=device,
                model_name=model_name, sim_task=sim_task, sim_cameras=sim_cameras,
                rollout_steps=rollout_steps, prediction_horizon_seconds=prediction_horizon_seconds,
                history_horizon_seconds=history_horizon_seconds, num_sample_frames=num_sample_frames,
                amp_dtype=amp_dtype,
            )
        scene_cfg, instruction = cls._select_task(sim_task, sim_num_tasks, batch, tokenizer)
        env = BimanualEnv(scene_cfg, EnvConfig())
        env.reset(np.random.default_rng(42))
        env.apply_gripper_offset(gripper_init_offset)
        renderer = mujoco.Renderer(env.model, 224, 224)
        ctrl_lo, ctrl_hi = env.model.actuator_ctrlrange[:, 0], env.model.actuator_ctrlrange[:, 1]

        cfg = getattr(model, "config", None)
        sim_fps = max(1, int(round(1.0 / max(1e-6, float(getattr(getattr(env, "config", None), "policy_dt", 0.1))))))
        pred_h = float(getattr(cfg, "prediction_horizon_seconds", None) or prediction_horizon_seconds)
        hist_h = float(getattr(cfg, "history_horizon_seconds", None) or history_horizon_seconds)
        n_hist = max(1, int(getattr(cfg, "num_sample_frames", None) or num_sample_frames))
        n_pred = max(1, int(getattr(cfg, "num_visual_predict_frames", 6) or 6))
        chunk_len = max(1, int(getattr(cfg, "action_chunk_size", 16) or 16))
        sampler = HorizonWindowSampler(
            fps=float(sim_fps), prediction_horizon_seconds=pred_h, history_horizon_seconds=hist_h,
            num_sample_frames=n_hist, num_predict_frames=n_pred, action_horizon=chunk_len,
        )
        active_cams = sim_cameras if int(getattr(cfg, "num_cameras", 1) or 1) == len(sim_cameras) else ("overhead_cam",)
        cam_buffers: dict[str, list[np.ndarray]] = {c: [] for c in active_cams}
        replan_period = min(6, max(1, sampler.round_half_up(pred_h * sim_fps)))
        dt_steps = sampler.pred_frames / max(1, chunk_len)

        frames, positions, states, ctrl_cmds, replan_records = [], [], [], [], []
        active_chunk: np.ndarray | None = None
        active_chunk_start = 0
        replan_steps = set(range(0, rollout_steps, replan_period))
        try:
            for t in range(rollout_steps):
                for cname in active_cams:
                    renderer.update_scene(env.data, camera=cname)
                    cam_buffers[cname].append(renderer.render().copy())
                frames.append(cam_buffers.get("overhead_cam", cam_buffers[active_cams[0]])[-1])
                positions.append(env.data.qpos.copy())
                st_now = np.concatenate([
                    env.data.qpos[env.left.qadr], [env.data.ctrl[env.left.grip]],
                    env.data.qpos[env.right.qadr], [env.data.ctrl[env.right.grip]],
                ]).astype(np.float32)
                states.append(st_now)
                if t in replan_steps:
                    hist_idx = sampler.history_indices(t, len(frames))
                    query_imgs = [cam_buffers[cname][i] for cname in active_cams for i in hist_idx]
                    imagined, imagined_depth, reply, pred_chunk = query_fn(
                        model, tokenizer, query_imgs, [states[i] for i in hist_idx], instruction, device,
                        amp_dtype=amp_dtype, cameras=active_cams if len(active_cams) > 1 else None,
                        frames_per_camera=n_hist,
                    )
                    ctrl_traj = None
                    if pred_chunk is not None and pred_chunk.shape[-1] >= 14:
                        start, stop = EmbodimentSlots.slice_for("aloha", int(pred_chunk.shape[-1]))
                        active_chunk = np.clip(pred_chunk[:, start:stop], -1.0, 1.0)
                        active_chunk_start = t
                        ctrl_traj = np.clip(
                            env.data.ctrl[:][None, :] + np.cumsum(active_chunk * env.action_scale[None, :] * float(dt_steps), axis=0),
                            ctrl_lo, ctrl_hi,
                        ).astype(np.float32)
                    replan_records.append((t, [frames[i] for i in hist_idx], imagined, imagined_depth, reply, ctrl_traj))
                if active_chunk is not None:
                    c_idx = int((t - active_chunk_start) / max(dt_steps, 1e-6))
                    cmd = np.clip(env.data.ctrl[:] + active_chunk[c_idx] * env.action_scale, ctrl_lo, ctrl_hi) if c_idx < len(active_chunk) else np.clip(env.data.ctrl[:], ctrl_lo, ctrl_hi)
                else:
                    cmd = np.clip(env.data.ctrl[:], ctrl_lo, ctrl_hi)
                ctrl_cmds.append(np.asarray(cmd, dtype=np.float32))
                env.data.ctrl[:] = cmd
                for _ in range(env.substeps):
                    mujoco.mj_step(env.model, env.data)
        finally:
            renderer.close()

        ctrl_arr = np.stack(ctrl_cmds, axis=0)
        replans = [
            Replan(
                step=step_idx,
                history=hist[:n_hist],
                future=(imagined or [frames[i] for i in sampler.future_indices(step_idx, len(frames), num_frames=n_pred)])[:n_pred],
                reply=reply or f"{model_name}: step {step_idx}/{max(len(frames) - 1, 1)}",
                chunk=pred_chunk if pred_chunk is not None else ctrl_arr[: min(chunk_len, len(ctrl_arr))],
                future_depth=(imagined_depth or [])[:n_pred],
            )
            for step_idx, hist, imagined, imagined_depth, reply, pred_chunk in replan_records
        ]
        return (
            EpisodeRecording(
                task="carry_bar", instruction=instruction, success=bool(env.is_success()),
                frames=frames, positions=positions, states=states, replans=replans, expert=ctrl_arr,
            ),
            env,
        )
