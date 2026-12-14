"""Generate default per-epoch visualizations: quadrant.gif, rollout_model_view.gif, rollout_task.gif."""

from __future__ import annotations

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


class EpochVisualizer:
    """Renders the three default per-epoch GIFs: quadrant, rollout_model_view, rollout_task."""

    def __init__(self, gif_width: int = 860, rollout_steps: int = 12, max_new_tokens: int = 16) -> None:
        self.gif_width = gif_width
        self.rollout_steps = rollout_steps
        self.max_new_tokens = max_new_tokens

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
    ) -> list[Path]:
        """Render ``rollout_model_view.gif`` and ``rollout_task.gif`` into ``out_dir``."""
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
                writer.save(TaskFilm(rec, cam, label).frames(every=2), task_path)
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
            )
        )
        if written:
            logger.info("epoch {} visualizations -> {}", epoch, ", ".join(map(str, written)))
        return written

    @torch.no_grad()
    def render_bimanual_actor(
        self,
        out_dir: str | Path,
        actor: torch.nn.Module,
        scene_cfg: SceneConfig,
        env_cfg: EnvConfig,
        *,
        seed: int = 10000,
        max_steps: int | None = None,
        model_name: str = "HALE-WAM PPO",
        every: int = 4,
    ) -> list[Path]:
        """Roll out a bimanual Actor in MuJoCo and write all 3 default GIFs."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        actor_cpu = actor.to("cpu").eval()
        env = BimanualEnv(scene_cfg, env_cfg)
        obs = env.reset(np.random.default_rng(seed))
        expert = ScriptedExpert(env, env.start_offset)
        renderer = mujoco.Renderer(env.model, 224, 224)

        limit = max_steps or env_cfg.max_steps
        frames, positions, states, ctrl_cmds, expert_cmds = [], [], [], [], []
        success = False
        try:
            for t in range(limit):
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

        ctrl_arr = np.stack(ctrl_cmds, axis=0)
        expert_arr = np.stack(expert_cmds, axis=0)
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
            positions=positions,
            states=states,
            replans=replans,
            expert=expert_arr,
        )

        mid = min(max(len(frames) // 3, 2), max(len(frames) - 1, 0))
        ctx_frames = frames[max(0, mid - 2) : mid + 1]
        fut_frames = frames[mid + 1 : min(len(frames), mid + 6)] or [frames[-1]]
        pred = ShowcasePrediction(
            instruction=rec.instruction,
            context=ctx_frames,
            future=fut_frames,
            sampling=[[f] for f in fut_frames],
            state=states[mid],
            true_actions=expert_arr[mid : mid + stride],
            predicted_actions=ctrl_arr[mid : mid + stride],
            footnote=f"{model_name} · seed {seed} · {'solved' if success else 'rollout'}",
            predicted_answer=f"Completed in {len(frames)} steps (success={success}).",
            seconds=round(mid * env.config.policy_dt, 1),
        )
        writer = FilmWriter(gif_width=self.gif_width, video=False)
        q_path = out_path / "quadrant"
        writer.save(BatchQuadrantFilm(pred, pace=1.0).frames(), q_path)
        written = [q_path.with_suffix(".gif")]

        label = RunLabel("MuJoCo · ALOHA 2", model_name)
        hand_view = HandPathView(rec, env.model, env.data, self._aloha_hands_fn(env))
        mv_path = out_path / "rollout_model_view"
        writer.save(ModelViewFilm(rec, hand_view, label).frames(every=every), mv_path)
        written.append(mv_path.with_suffix(".gif"))

        cam = SceneCamera(env.model, env.data, ["overhead_cam", "teleoperator_pov"])
        try:
            task_path = out_path / "rollout_task"
            writer.save(TaskFilm(rec, cam, label).frames(every=every), task_path)
            written.append(task_path.with_suffix(".gif"))
        finally:
            cam.close()

        logger.info("bimanual visualizations -> {}", ", ".join(map(str, written)))
        return written
