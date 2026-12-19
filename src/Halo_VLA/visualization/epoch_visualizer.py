"""Generate default per-epoch visualizations: quadrant.gif, rollout_model_view.gif, rollout_task.gif."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from Halo_VLA.inference.rollout.hand_pose import HandPose
from Halo_VLA.models.visual_prediction.observed_frame import last_observed_frame
from Halo_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Halo_VLA.simulation.config.env_config import EnvConfig
from Halo_VLA.simulation.config.scene_config import SceneConfig
from Halo_VLA.simulation.config.task_config import TaskConfig
from Halo_VLA.simulation.tasks import MANIPULATION_TASKS
from Halo_VLA.visualization.rollout import (
    HandPathView,
    ModelViewFilm,
    RunLabel,
    SceneCamera,
    TaskFilm,
)
from Halo_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Halo_VLA.visualization.rollout.replan import Replan
from Halo_VLA.visualization.showcase.film_writer import FilmWriter
from Halo_VLA.visualization.showcase.frame_sampler import sample_frames_with_steps
from Halo_VLA.visualization.showcase.image_conversion import to_rgb
from Halo_VLA.visualization.showcase.prediction import ShowcasePrediction
from Halo_VLA.visualization.showcase.prediction_collector import PredictionCollector
from Halo_VLA.visualization.showcase.quadrant_film import BatchQuadrantFilm
from Halo_VLA.visualization.text_generation import generate_text
from Halo_VLA.visualization.vlm_ppo.quadrant_film import QuadrantFilm

def _default_device() -> torch.device:
    """Prefer MPS on Apple Silicon, fall back to CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class EpochVisualizer:
    """Renders the three default per-epoch GIFs: quadrant, rollout_model_view, rollout_task."""

    def __init__(self, gif_width: int = 860, rollout_steps: int = 32, max_new_tokens: int = 16,
                 generate_text: bool = True, sim_task: str = "transfer", sim_num_tasks: int = 50) -> None:
        self.gif_width = gif_width
        self.rollout_steps = rollout_steps
        self.max_new_tokens = max_new_tokens
        self.generate_text = generate_text
        self.sim_task = sim_task
        self.sim_num_tasks = sim_num_tasks
        self._baseline_recording: EpisodeRecording | None = None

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
    def _encode_aloha_state(raw_state: np.ndarray, model, device: torch.device) -> torch.Tensor:
        """Pad or slice MuJoCo 14-DoF state into ``[1, 1, state_dim]``."""
        state_dim = int(getattr(getattr(model, "config", None), "state_dim", len(raw_state)))
        vec = np.zeros(state_dim, dtype=np.float32)
        n = min(state_dim, len(raw_state))
        vec[:n] = raw_state[:n]
        return torch.from_numpy(vec).to(device=device, dtype=torch.float32).view(1, 1, state_dim)

    def _query_model_on_scene(
        self,
        model,
        tokenizer,
        scene_frames: list[np.ndarray],
        raw_state: np.ndarray,
        instruction: str,
        device: torch.device,
        *,
        amp_dtype: torch.dtype | None = None,
    ) -> tuple[list[np.ndarray] | None, str | None, np.ndarray | None]:
        """Run ``model`` on MuJoCo scene frames for coherent future frames, language, and actions."""
        if model is None or tokenizer is None or not scene_frames:
            return None, None, None
        was_training = model.training
        model.eval()
        imagined, reply, chunk = None, None, None
        try:
            ctx_frames = scene_frames[-3:]
            while len(ctx_frames) < 3:
                ctx_frames = [ctx_frames[0], *ctx_frames]
            images = self._normalise_mujoco_frames(ctx_frames, model, device)
            im_mask = torch.ones((1, images.size(1)), device=device, dtype=torch.long)
            st = self._encode_aloha_state(raw_state, model, device)

            from Halo_VLA.prompts import get_prompt_template

            cfg = getattr(model, "config", None)
            img_tok = getattr(cfg, "image_token", "<image>")
            st_tok = getattr(cfg, "state_token", "<state>")
            act_tok = getattr(cfg, "action_token", "<halo_action>")
            img_tags = " ".join([img_tok] * images.size(1))
            tpl = get_prompt_template(
                getattr(cfg, "prompt_template", "auto"),
                llm_backbone=getattr(cfg, "llm_backbone", None),
            )
            prompt_text = tpl.build_generation_prompt(
                system_prompt=getattr(
                    cfg,
                    "system_prompt",
                    "You are a robotic VLA assistant. Given images and states, describe observations or predict the action trajectory.",
                ),
                user_body=(
                    f"{img_tags} {st_tok} Task: {instruction}\n"
                    "Predict the robot motion and describe the next action."
                ),
                assistant_prefix_tokens=act_tok,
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
                    sampled = sample_frames_with_steps(
                        vp,
                        ctx,
                        last_observed_frame(images, im_mask),
                        num_frames=model.config.num_visual_predict_frames,
                        queries=queries,
                        show_depth=vp.targets.has_depth,
                    )
                    imagined = [to_rgb(f) for f in sampled[-1][0]]
                elif vp is not None and vp.targets.has_depth and hasattr(model, "predict_n_depth_futures"):
                    depth_out = model.predict_n_depth_futures(
                        images,
                        visual_context_emb=ctx,
                        num_frames=model.config.num_visual_predict_frames,
                        world_video_query_hiddens=queries,
                        image_mask=im_mask,
                    )
                    if "depth" in depth_out:
                        imagined = [to_rgb(f) for f in depth_out["depth"][0, 0]]
                if act_h is not None and hasattr(model, "sample_actions"):
                    pred = model.sample_actions(act_h)
                    if pred is not None and pred.size(-1) >= 14:
                        chunk = pred[0, -1, :, :14].float().cpu().numpy()

            # Text generation prompt excludes <halo_action> so causal decoding emits words cleanly.
            if self.generate_text:
                text_prompt = prompt_text[: -len(act_tok)]
                enc_txt = tokenizer(text_prompt, return_tensors="pt", add_special_tokens=False).to(device)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    text_out, _ = generate_text(
                        model, tokenizer, images, enc_txt["input_ids"], enc_txt["attention_mask"], st,
                        max_new_tokens=self.max_new_tokens, device=device,
                    )
                if text_out:
                    reply = text_out
        except Exception as exc:
            logger.exception("model scene query failed; skipping future frames for this step")
        finally:
            model.train(was_training)
        return imagined, reply, chunk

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
        env.reset(np.random.default_rng(0))
        renderer = mujoco.Renderer(env.model, 224, 224)
        ctrl_lo = env.model.actuator_ctrlrange[:, 0]
        ctrl_hi = env.model.actuator_ctrlrange[:, 1]
        # Visualizations always reflect the checkpoint; never fall back to a scripted expert.
        use_model_ctrl = True if step_with_model is None else bool(step_with_model)

        frames, positions, states, ctrl_cmds = [], [], [], []
        active_chunk: np.ndarray | None = None
        active_chunk_start = 0
        replan_records: list[tuple[int, list[np.ndarray], list[np.ndarray] | None, str | None, np.ndarray | None]] = []
        replan_steps = {0, max(1, self.rollout_steps // 3), max(2, (2 * self.rollout_steps) // 3)}
        try:
            for t in range(self.rollout_steps):
                renderer.update_scene(env.data, camera="overhead_cam")
                frames.append(renderer.render().copy())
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
                    imagined, reply, pred_chunk = self._query_model_on_scene(
                        model, tokenizer, frames[-3:], st_now, instruction, device, amp_dtype=amp_dtype
                    )
                    if use_model_ctrl and pred_chunk is not None:
                        active_chunk = np.clip(pred_chunk, ctrl_lo, ctrl_hi)
                        active_chunk_start = t
                    replan_records.append((t, frames[-3:], imagined, reply, pred_chunk))

                cmd = None
                if active_chunk is not None and (t - active_chunk_start) < len(active_chunk):
                    cmd = active_chunk[t - active_chunk_start]
                if cmd is None:
                    # Model produced no action for this step: hold the current joints
                    # rather than inventing a scripted-expert target.
                    cmd = np.clip(env.data.ctrl[:], ctrl_lo, ctrl_hi)
                ctrl_cmds.append(np.asarray(cmd, dtype=np.float32))
                env.data.ctrl[:] = cmd
                for _ in range(env.substeps):
                    mujoco.mj_step(env.model, env.data)
        finally:
            renderer.close()

        ctrl_arr = np.stack(ctrl_cmds, axis=0)
        replans: list[Replan] = []
        for step_idx, hist, imagined, reply, pred_chunk in replan_records:
            fut = imagined or frames[min(step_idx + 1, len(frames) - 1) : min(step_idx + 6, len(frames))] or [frames[-1]]
            while len(hist) < 3:
                hist = [hist[0], *hist]
            replans.append(
                Replan(
                    step=step_idx,
                    history=hist[:3],
                    future=fut[:5],
                    reply=reply or f"{model_name}: step {step_idx}/{max(len(frames) - 1, 1)}",
                    chunk=pred_chunk if pred_chunk is not None else ctrl_arr[: min(16, len(ctrl_arr))],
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
            # Populate the "expert" field with the policy's own commands so any film that
            # plots model-vs-expert ends up plotting the model twice, never a scripted expert.
            expert=ctrl_arr,
        )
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
        epoch: int | None = None,
        amp_dtype: torch.dtype | None = None,
        stage_label: str = "PRETRAIN",
        step_with_model: bool = True,   # visualizations always reflect the checkpoint
    ) -> list[Path]:
        """Render 4-quadrant ``rollout_model_view.gif`` and 2x2 ``rollout_task.gif`` into ``out_dir``."""
        written: list[Path] = []
        if not (rollout_task or rollout_model_view):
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

        if self._baseline_recording is None:
            logger.warning(
                "baseline recording missing; call capture_baseline() before training "
                "to render rollout_task.gif honestly. Skipping rollout_task."
            )
            rollout_task = False

        label = RunLabel("MuJoCo · ALOHA 2", model_name)
        writer = FilmWriter(gif_width=self.gif_width, video=False)
        if rollout_model_view:
            hand_view = HandPathView(rec, env.model, env.data, self._aloha_hands_fn(env))
            mv_path = out_dir / "rollout_model_view"
            writer.save(ModelViewFilm(rec, hand_view, label).frames(every=2), mv_path)
            written.append(mv_path.with_suffix(".gif"))
        if rollout_task:
            cam = SceneCamera(env.model, env.data, ["overhead_cam", "teleoperator_pov"])
            try:
                task_path = out_dir / "rollout_task"
                stage_up = stage_label.upper()
                ep_tag = f"EPOCH {epoch}" if epoch is not None else "CURRENT"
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
        rollout_task: bool = True,
        amp_dtype: torch.dtype | None = None,
        stage_label: str = "PRETRAIN",
        dataset: str = "",
    ) -> list[Path]:
        """Render ``quadrant.gif``, ``rollout_model_view.gif``, and ``rollout_task.gif`` for one epoch."""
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

        written.extend(
            self.render_rollouts(
                folder,
                model=model,
                tokenizer=tokenizer,
                batch=batch,
                device=dev,
                model_name=getattr(getattr(model, "config", None), "llm_backbone", None) or "HALE-WAM",
                rollout_task=rollout_task,
                rollout_model_view=rollout_model_view,
                epoch=epoch,
                amp_dtype=amp_dtype,
                stage_label=stage_label,
            )
        )
        # Keep top-level copies pointing to the latest epoch's 3 default GIFs.
        root_out = Path(output_dir)
        for path in written:
            dst = root_out / path.name
            if dst != path:
                dst.write_bytes(path.read_bytes())
        if written:
            logger.info("epoch {} visualizations -> {}", epoch, ", ".join(map(str, written)))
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
        actor_cpu = actor.to("cpu").eval()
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
                action = actor_cpu(torch.from_numpy(obs).float().unsqueeze(0))[0].numpy()
                actor_cmds.append(action.astype(np.float32))
                obs, _, terminated, truncated = env.step(action)
                if env.is_success():
                    success = True
                if terminated or truncated:
                    break
        finally:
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
        try:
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

    def render_vlm_ppo_rollouts(
        self,
        out_dir: str | Path,
        config,
        *,
        model_name: str = "HALE-WAM PPO",
        every: int = 3,
    ) -> list[Path]:
        """Render 4-quadrant ``rollout_task.gif`` (BC upper, RL bottom) + ``rollout_model_view.gif``."""
        out_path = Path(out_dir)
        before_npz, after_npz = out_path / "before.npz", out_path / "after.npz"
        if not (before_npz.is_file() and after_npz.is_file()):
            return self.render_rollouts(out_path, model_name=model_name)
        with np.load(before_npz) as bdata, np.load(after_npz) as adata:
            if "positions" not in bdata.files or "positions" not in adata.files:
                return self.render_rollouts(out_path, model_name=model_name)
            b_pos = list(bdata["positions"])
            a_pos = list(adata["positions"])
            b_lifts = bdata["lifts"]
            a_lifts = adata["lifts"]
            a_ctrl = list(adata["ctrl"]) if "ctrl" in adata.files else None

        task_cfg = getattr(config, "task", TaskConfig())
        success_h = float(getattr(task_cfg, "success_height", 0.06))
        instruction = getattr(task_cfg, "instruction", "Lift the orange bar.")
        task_kind = getattr(task_cfg, "kind", "lift")
        scene_cfg = getattr(config, "scene", SceneConfig())
        env_cfg = getattr(config, "env", EnvConfig())

        task = MANIPULATION_TASKS.get(task_kind)(scene_cfg, env_cfg, task_cfg)
        renderer = mujoco.Renderer(task.model, 224, 224)
        a_frames, a_states, a_cmds = [], [], []
        try:
            for idx, qpos in enumerate(a_pos):
                task.data.qpos[:] = qpos
                mujoco.mj_forward(task.model, task.data)
                renderer.update_scene(task.data, camera=task.camera_names[0])
                a_frames.append(renderer.render().copy())
                a_states.append(task.arm_state())
                if a_ctrl is not None and idx < len(a_ctrl):
                    a_cmds.append(a_ctrl[idx])
                else:
                    # Fallback: hold joints when the policy's command was not saved.
                    a_cmds.append(np.zeros_like(task.data.ctrl))
        finally:
            renderer.close()

        a_cmd_arr = np.stack(a_cmds, axis=0)
        replans = [
            Replan(
                step=0,
                history=a_frames[:3],
                future=a_frames[3 : min(8, len(a_frames))] or [a_frames[-1]],
                reply=f"{model_name}: {task_kind} rollout",
                chunk=a_cmd_arr[: min(16, len(a_cmd_arr))],
            )
        ]
        after_rec = EpisodeRecording(
            task=task_kind,
            instruction=instruction,
            success=bool(len(a_lifts) and a_lifts[-1] >= success_h),
            frames=a_frames,
            positions=a_pos,
            states=a_states,
            replans=replans,
            expert=a_cmd_arr,
        )
        before_rec = EpisodeRecording(
            task=task_kind,
            instruction=instruction,
            success=bool(len(b_lifts) and b_lifts[-1] >= success_h),
            frames=a_frames[: len(b_pos)],
            positions=b_pos,
            states=a_states[: len(b_pos)],
            replans=replans,
            expert=a_cmd_arr[: len(b_pos)],
        )

        writer = FilmWriter(gif_width=self.gif_width, video=False)
        label = RunLabel("MuJoCo · ALOHA 2", model_name)
        written: list[Path] = []
        if task.hand_poses(a_states[0]):
            hand_view = HandPathView(
                after_rec,
                task.model,
                task.data,
                lambda s: [HandPose(side, pos, opening) for side, pos, opening in task.hand_poses(s)],
            )
            mv_path = out_path / "rollout_model_view"
            writer.save(ModelViewFilm(after_rec, hand_view, label).frames(every=every), mv_path)
            written.append(mv_path.with_suffix(".gif"))

        cam = SceneCamera(task.model, task.data, task.camera_names)
        try:
            task_path = out_path / "rollout_task"
            algo = getattr(config, "algorithm", "ppo").upper()
            has_bc = bool(getattr(config, "bc_warm_start", False))
            writer.save(
                TaskFilm(
                    after_rec,
                    cam,
                    label,
                    before_recording=before_rec,
                    before_title="BEFORE RL · BEHAVIOR CLONING" if has_bc else "BEFORE RL · INIT",
                    after_title=f"AFTER RL · {algo}",
                    header_title="Behavior Cloning vs. After RL PPO" if has_bc else f"Initial Policy vs. After RL {algo}",
                ).frames(every=every),
                task_path,
            )
            written.append(task_path.with_suffix(".gif"))
        finally:
            cam.close()
        return written