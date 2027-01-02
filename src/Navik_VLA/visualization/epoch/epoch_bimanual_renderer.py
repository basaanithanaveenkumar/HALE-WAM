"""Rolls out bimanual RL/BC actors in MuJoCo and writes quadrant, model-view, and task GIFs."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from loguru import logger

from Navik_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Navik_VLA.simulation.config.env_config import EnvConfig
from Navik_VLA.simulation.config.scene_config import SceneConfig
from Navik_VLA.visualization.epoch.epoch_recording_builder import EpochRecordingBuilder
from Navik_VLA.visualization.rollout import (
    HandPathView,
    ModelViewFilm,
    RunLabel,
    SceneCamera,
    TaskFilm,
)
from Navik_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Navik_VLA.visualization.rollout.replan import Replan
from Navik_VLA.visualization.showcase.film_writer import FilmWriter
from Navik_VLA.visualization.showcase.prediction import ShowcasePrediction
from Navik_VLA.visualization.showcase.quadrant_film import BatchQuadrantFilm
from Navik_VLA.visualization.vlm_ppo.quadrant_film import QuadrantFilm


class EpochBimanualRenderer:
    """Evaluates and visualizes a bimanual actor (optionally alongside a BC baseline)."""

    @staticmethod
    @torch.no_grad()
    def rollout_bimanual(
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
        goal_y = float(scene_cfg.start_y + scene_cfg.shift)
        goal_span = max(abs(goal_y - float(scene_cfg.start_y)), 1e-4)
        limit = max_steps or env_cfg.max_steps
        frames, positions, states, ctrl_cmds, actor_cmds, lifts, scores = [], [], [], [], [], [], []
        success = False
        try:
            for _ in range(limit):
                renderer.update_scene(env.data, camera=camera)
                frames.append(renderer.render().copy())
                positions.append(env.data.qpos.copy())
                states.append(
                    np.concatenate([
                        env.data.qpos[env.left.qadr], [env.data.ctrl[env.left.grip]],
                        env.data.qpos[env.right.qadr], [env.data.ctrl[env.right.grip]],
                    ]).astype(np.float32)
                )
                bar_y = float(env.data.qpos[env.bar_qadr + 1])
                bar_z = float(env.data.qpos[env.bar_qadr + 2])
                lifts.append(bar_z - start_bar_z)
                progress = float(np.clip(1.0 - abs(bar_y - goal_y) / goal_span, 0.0, 1.0))
                scores.append(1.0 if env.is_success() else progress)
                ctrl_cmds.append(env.data.ctrl.astype(np.float32).copy())
                action = actor(torch.from_numpy(obs).float().unsqueeze(0).to(actor_device))[0].detach().cpu().numpy()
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
            "env": env, "frames": frames, "positions": positions, "states": states,
            "ctrl": np.stack(ctrl_cmds, axis=0), "expert": np.stack(actor_cmds, axis=0),
            "lifts": np.asarray(lifts, dtype=np.float32), "scores": np.asarray(scores, dtype=np.float32),
            "success": success,
        }

    @classmethod
    @torch.no_grad()
    def render(
        cls,
        out_dir: str | Path,
        actor: torch.nn.Module,
        scene_cfg: SceneConfig,
        env_cfg: EnvConfig,
        *,
        gif_width: int = 860,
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
        rl_roll = cls.rollout_bimanual(actor, scene_cfg, env_cfg, seed, max_steps, camera="overhead_cam")
        env, frames, ctrl_arr, expert_arr, success = rl_roll["env"], rl_roll["frames"], rl_roll["ctrl"], rl_roll["expert"], rl_roll["success"]

        stride = 16
        replans = [
            Replan(
                step=start,
                history=frames[max(0, start - 2) : start + 1],
                future=frames[start + 1 : min(len(frames), start + 6)] or [frames[-1]],
                reply=f"{model_name}: step {start}/{len(frames)} (success={success})",
                chunk=ctrl_arr[start : start + stride],
            )
            for start in range(0, len(frames), stride)
        ]
        has_hurdle = getattr(scene_cfg, "hurdle_height", 0.0) > 0.0
        default_instr = (
            "Grasp the orange bar with both ALOHA arms, lift it cleanly over the central hurdle, and place it on the goal stand."
            if has_hurdle
            else "Grasp the orange bar with both ALOHA arms and move it cleanly to the goal stand."
        )
        rec = EpisodeRecording(
            task="hurdle_transfer" if has_hurdle else "carry_bar",
            instruction=default_instr, success=success, frames=frames,
            positions=rl_roll["positions"], states=rl_roll["states"], replans=replans, expert=expert_arr,
        )
        writer = FilmWriter(gif_width=gif_width, video=False)
        q_path = out_path / "quadrant.gif"
        before_rec: EpisodeRecording | None = None
        if bc_actor is not None:
            bc_roll = cls.rollout_bimanual(bc_actor, scene_cfg, env_cfg, seed, max_steps, camera="teleoperator_pov")
            rl_side = cls.rollout_bimanual(actor, scene_cfg, env_cfg, seed, max_steps, camera="teleoperator_pov")
            before_rec = EpisodeRecording(
                task="carry_bar", instruction=rec.instruction, success=bc_roll["success"],
                frames=bc_roll["frames"], positions=bc_roll["positions"], states=bc_roll["states"],
                replans=replans, expert=expert_arr,
            )
            for fname, roll in (("before.npz", bc_roll), ("after.npz", rl_side)):
                steps = np.arange(0, len(roll["frames"]), max(every, 1))
                np.savez_compressed(
                    out_path / fname,
                    frames=np.asarray([roll["frames"][i] for i in steps], dtype=np.uint8),
                    scores=roll["scores"][steps], lifts=roll["lifts"], score_steps=steps,
                    positions=np.asarray(roll["positions"], dtype=np.float32),
                    ctrl=np.asarray(roll["ctrl"], dtype=np.float32),
                )
            (out_path / "results.json").write_text(json.dumps({
                "config": {"task": {"instruction": rec.instruction}, "judge": {"name": "goal_progress", "model_id": "BC -> RL PPO"}},
                "before": {"judge_score": float(bc_roll["scores"][-1]), "max_lift": float(bc_roll["lifts"].max()), "success_rate": float(bc_roll["success"])},
                "after": {"judge_score": float(rl_side["scores"][-1]), "max_lift": float(rl_side["lifts"].max()), "success_rate": float(rl_side["success"])},
            }, indent=1))
            QuadrantFilm().render(out_path, q_path)
            written = [q_path]
        else:
            mid = min(max(len(frames) // 3, 2), max(len(frames) - 1, 0))
            fut_frames = frames[mid + 1 : min(len(frames), mid + 6)] or [frames[-1]]
            pred = ShowcasePrediction(
                instruction=rec.instruction, context=frames[max(0, mid - 2) : mid + 1],
                future=fut_frames, sampling=[[f] for f in fut_frames], state=rl_roll["states"][mid],
                true_actions=expert_arr[mid : mid + stride], predicted_actions=ctrl_arr[mid : mid + stride],
                footnote=f"{model_name} · seed {seed} · {'solved' if success else 'rollout'}",
                predicted_answer=f"Completed in {len(frames)} steps (success={success}).",
                seconds=round(mid * env.config.policy_dt, 1),
            )
            writer.save(BatchQuadrantFilm(pred, pace=1.0).frames(), q_path.with_suffix(""))
            written = [q_path]

        from Navik_VLA.simulation.robots.bimanual_panda_env import BimanualPandaEnv

        is_panda = isinstance(env, BimanualPandaEnv)
        label = RunLabel("MuJoCo · BimanualPanda (CoRL)" if is_panda else "MuJoCo · ALOHA 2", model_name)
        hands_fn = EpochRecordingBuilder.panda_hands_fn(env) if is_panda else EpochRecordingBuilder.aloha_hands_fn(env)
        mv_path = out_path / "rollout_model_view"
        writer.save(ModelViewFilm(rec, HandPathView(rec, env.model, env.data, hands_fn), label).frames(every=every), mv_path)
        written.append(mv_path.with_suffix(".gif"))
        cam_pair = ["head", "front"] if is_panda else ["overhead_cam", "teleoperator_pov"]
        cam = SceneCamera(env.model, env.data, cam_pair)
        full_writer = FilmWriter(gif_width=None, video=False)
        try:
            after_path = out_path / "rollout_after"
            full_writer.save(TaskFilm(rec, cam, label, single_title=after_title, single_badge_fill=(37, 99, 235), header_title=header_title).frames(every=every), after_path)
            written.append(after_path.with_suffix(".gif"))
            if before_rec is not None:
                before_path = out_path / "rollout_before"
                full_writer.save(TaskFilm(before_rec, cam, label, single_title=before_title, single_badge_fill=(100, 116, 139), header_title=header_title).frames(every=every), before_path)
                written.append(before_path.with_suffix(".gif"))
            task_path = out_path / "rollout_task"
            writer.save(TaskFilm(rec, cam, label, before_recording=before_rec, before_title=before_title, after_title=after_title, header_title=header_title).frames(every=every), task_path)
            written.append(task_path.with_suffix(".gif"))
        finally:
            cam.close()
        logger.info("bimanual visualizations -> {}", ", ".join(map(str, written)))
        return written
