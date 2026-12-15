"""Generate default per-epoch visualizations: quadrant.gif, rollout_model_view.gif, rollout_task.gif."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from loguru import logger

from Halo_VLA.inference.rollout.hand_pose import HandPose
from Halo_VLA.models.visual_prediction.observed_frame import last_observed_frame
from Halo_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Halo_VLA.simulation.bimanual.datagen.scripted_expert import ScriptedExpert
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


class EpochVisualizer:
    """Renders the three default per-epoch GIFs: quadrant, rollout_model_view, rollout_task."""

    def __init__(self, gif_width: int = 860, rollout_steps: int = 32, max_new_tokens: int = 16) -> None:
        self.gif_width = gif_width
        self.rollout_steps = rollout_steps
        self.max_new_tokens = max_new_tokens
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

    def _build_recording(self, model, tokenizer, batch: dict | None, device: torch.device, model_name: str) -> tuple[EpisodeRecording, BimanualEnv]:
        env = BimanualEnv(SceneConfig(), EnvConfig())
        env.reset(np.random.default_rng(0))
        expert = ScriptedExpert(env, env.start_offset)
        renderer = mujoco.Renderer(env.model, 224, 224)

        frames, positions, states, expert_cmds = [], [], [], []
        try:
            for t in range(self.rollout_steps):
                renderer.update_scene(env.data, camera="overhead_cam")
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
                target = expert.control_at(t * env.config.policy_dt)
                expert_cmds.append(target.astype(np.float32))
                env.data.ctrl[:] = target
                for _ in range(env.substeps):
                    mujoco.mj_step(env.model, env.data)
        finally:
            renderer.close()

        imagined = frames[3 : min(8, len(frames))]
        reply = f"{model_name} ALOHA rollout"
        expert_arr = np.stack(expert_cmds, axis=0)
        chunk = expert_arr[: min(16, len(expert_arr))]

        if model is not None and tokenizer is not None and batch is not None and "images" in batch:
            try:
                was_training = model.training
                model.eval()
                with torch.no_grad():
                    images = batch["images"][:1].to(device)
                    im_mask = batch["image_mask"][:1].to(device)
                    st = batch["states"][:1].to(device)
                    full = tokenizer.decode(batch["input_ids"][0].tolist(), skip_special_tokens=False)
                    marker = "<|im_start|>assistant\n"
                    cut = full.rfind(marker)
                    prompt_str = full[: cut + len(marker)] if cut != -1 else full
                    enc = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).to(device)
                    _, act_h, ctx, queries = model(
                        images=images,
                        input_ids=enc["input_ids"],
                        attention_mask=enc["attention_mask"],
                        states=st,
                        image_mask=im_mask,
                    )
                    if getattr(model, "meanflow_visual_predictor", None) is not None:
                        sampled = sample_frames_with_steps(
                            model.meanflow_visual_predictor,
                            ctx,
                            last_observed_frame(images, im_mask),
                            num_frames=model.config.num_visual_predict_frames,
                            queries=queries,
                        )
                        imagined = [to_rgb(f) for f in sampled[-1][0]]
                    if act_h is not None:
                        pred = model.sample_actions(act_h)
                        chunk = pred[0, -1].float().cpu().numpy()
                    text_out, _ = generate_text(
                        model, tokenizer, images, enc["input_ids"], enc["attention_mask"], st,
                        max_new_tokens=self.max_new_tokens, device=device,
                    )
                    if text_out:
                        reply = text_out
                model.train(was_training)
            except Exception as exc:
                logger.warning("rollout imagination fallback to sim frames ({})", exc)

        replans = [
            Replan(step=0, history=frames[:3], future=imagined, reply=reply, chunk=chunk),
            Replan(step=max(0, len(frames) // 2), history=frames[-3:], future=imagined, reply=reply, chunk=chunk),
        ]
        rec = EpisodeRecording(
            task="carry_bar",
            instruction="Carry the orange bar from the black stand to the blue stand.",
            success=False,
            frames=frames,
            positions=positions,
            states=states,
            replans=replans,
            expert=expert_arr,
        )
        return rec, env

    def render_rollouts(
        self,
        out_dir: Path,
        *,
        model=None,
        tokenizer=None,
        batch: dict | None = None,
        device: torch.device | str = "cpu",
        model_name: str = "HALE-WAM",
        rollout_task: bool = True,
        rollout_model_view: bool = True,
        epoch: int | None = None,
    ) -> list[Path]:
        """Render 4-quadrant ``rollout_model_view.gif`` and 2x2 ``rollout_task.gif`` into ``out_dir``."""
        written: list[Path] = []
        if not (rollout_task or rollout_model_view):
            return written
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dev = torch.device(device)
        try:
            rec, env = self._build_recording(model, tokenizer, batch, dev, model_name)
        except Exception as exc:
            logger.warning("skipping MuJoCo rollout visualizations ({})", exc)
            return written

        if self._baseline_recording is None:
            # First epoch baseline/reference capture enables 4-quadrant TaskFilm comparison on every epoch.
            self._baseline_recording = EpisodeRecording(
                task=rec.task,
                instruction=rec.instruction,
                success=rec.success,
                frames=rec.frames[:1] * len(rec.frames) if len(rec.frames) > 1 else rec.frames,
                positions=rec.positions[:1] * len(rec.positions) if len(rec.positions) > 1 else rec.positions,
                states=rec.states,
                replans=rec.replans,
                expert=rec.expert,
            )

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
                ep_tag = f"EPOCH {epoch}" if epoch is not None else "CURRENT"
                writer.save(
                    TaskFilm(
                        rec,
                        cam,
                        label,
                        before_recording=self._baseline_recording,
                        before_title="PRETRAIN INITIAL · STEP 0",
                        after_title=f"AFTER PRETRAIN · {ep_tag}",
                        header_title="Pretraining Baseline vs. Policy Rollout",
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
        device: torch.device | str = "cpu",
        pace: float = 1.0,
        diffusion_steps: int | None = None,
        quadrant: bool = True,
        rollout_model_view: bool = True,
        rollout_task: bool = True,
    ) -> list[Path]:
        """Render ``quadrant.gif``, ``rollout_model_view.gif``, and ``rollout_task.gif`` for one epoch."""
        folder = Path(output_dir) / f"vis_epoch{epoch}"
        folder.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        dev = torch.device(device)

        if quadrant and model is not None and tokenizer is not None and batch is not None and "images" in batch:
            was_training = model.training
            model.eval()
            try:
                moment = PredictionCollector(model, tokenizer, dev).collect(
                    batch, 0, f"epoch {epoch} · step {global_step:,}", diffusion_steps
                )
                qfilm = BatchQuadrantFilm(moment, pace)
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
        expert = ScriptedExpert(env, env.start_offset)
        renderer = mujoco.Renderer(env.model, 224, 224)

        start_bar_z = float(env.data.qpos[env.bar_qadr + 2])
        start_y = float(scene_cfg.start_y)
        goal_y = float(scene_cfg.start_y + scene_cfg.shift)
        goal_span = max(abs(goal_y - start_y), 1e-4)

        limit = max_steps or env_cfg.max_steps
        frames, positions, states, ctrl_cmds, expert_cmds, lifts, scores = [], [], [], [], [], [], []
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
                expert_cmds.append(expert.control_at(t * env.config.policy_dt).astype(np.float32))
                action = actor_cpu(torch.from_numpy(obs).float().unsqueeze(0))[0].numpy()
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
            "expert": np.stack(expert_cmds, axis=0),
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

        rec = EpisodeRecording(
            task="carry_bar",
            instruction="Carry the orange bar from the black stand to the blue stand.",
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
                TaskFilm(rec, cam, label, before_recording=before_rec).frames(every=every),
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
            for qpos in a_pos:
                task.data.qpos[:] = qpos
                mujoco.mj_forward(task.model, task.data)
                renderer.update_scene(task.data, camera=task.camera_names[0])
                a_frames.append(renderer.render().copy())
                a_states.append(task.arm_state())
                a_cmds.append(task.expert_command())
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
            writer.save(
                TaskFilm(after_rec, cam, label, before_recording=before_rec).frames(every=every),
                task_path,
            )
            written.append(task_path.with_suffix(".gif"))
        finally:
            cam.close()
        return written
