"""Runs a batch of episodes in lock-step and has a judge reward them."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from contextlib import nullcontext

import numpy as np
import torch

from Halo_VLA.core.device import empty_cache
from Halo_VLA.rl.policy.hale_trunk import HaleTrunk
from Halo_VLA.rl.policy.image_resizer import ImageResizer
from Halo_VLA.rl.vlm_reward.judged_episode import JudgedEpisode
from Halo_VLA.rl.vlm_reward.reward_judge import RewardJudge
from Halo_VLA.simulation.tasks.manipulation_task import ManipulationTask


class JudgedRolloutPool:
    """Has the same ``collect`` as :class:`RolloutPool`, so :class:`PPOTrainer` can use it.

    The observation stored for PPO is the frozen trunk's feature vector, so the trunk runs once
    per environment step and never again during the updates.

    Args:
        task_builder: makes one independent :class:`ManipulationTask` per parallel episode.
        trunk: frozen feature extractor, already on ``device``.
        judge: gives the reward.
        every_steps: the judge looks after every this many steps; its score is the reward of
            each step since its previous look.
    """

    def __init__(
        self,
        task_builder: Callable[[], ManipulationTask],
        trunk: HaleTrunk,
        judge: RewardJudge,
        every_steps: int,
        device: str,
        baseline_score: float = 0.0,
        progress_weight: float = 0.0,
        gpu_monitor=None,
        default_gripper_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.task_builder, self.trunk, self.judge = task_builder, trunk, judge
        self.every_steps, self.device = every_steps, device
        self.baseline_score, self.progress_weight = baseline_score, progress_weight
        self.gpu_monitor = gpu_monitor
        self.default_gripper_offset = tuple(float(v) for v in default_gripper_offset)
        self.tasks: list[ManipulationTask] = [task_builder()]
        self.renderer = self.tasks[0].new_renderer()
        self.resize = ImageResizer(trunk.model_config.img_size)

    @torch.no_grad()
    def _observe(
        self,
        tasks: list[ManipulationTask],
        history: list[list[deque[np.ndarray]]] | None = None,
        state_history: list[deque[np.ndarray]] | None = None,
    ) -> tuple[list[np.ndarray], torch.Tensor]:
        """Camera frames and trunk features ``[n, F]`` of the running episodes."""
        frames = [task.render(self.renderer) for task in tasks]
        num_cams = max(1, int(getattr(self.trunk.model_config, "num_cameras", 1)))
        num_hist = max(1, int(getattr(self.trunk, "num_sample_frames", 1)))
        hist_h = getattr(self.trunk.model_config, "history_horizon_seconds", None)
        env_cfg = getattr(getattr(tasks[0], "env", None), "config", None)
        policy_dt = float(getattr(env_cfg, "policy_dt", 0.1))
        hist_stride = (
            max(1, int(round(float(hist_h) / (max(1e-6, policy_dt) * max(1, num_hist - 1)))))
            if (num_hist > 1 and hist_h is not None and float(hist_h) > 0)
            else 1
        )
        if len(tasks[0].camera_names) >= num_cams:
            cam_names = list(tasks[0].camera_names[:num_cams])
        elif num_cams > 1:
            cam_names = ["overhead_cam", "wrist_cam_left", "wrist_cam_right"][:num_cams]
        else:
            cam_names = [tasks[0].camera_names[0]]
        if num_cams > 1 or num_hist > 1:
            per_task = []
            for t_idx, task in enumerate(tasks):
                cam_imgs = []
                for c_idx, cam_name in enumerate(cam_names):
                    self.renderer.update_scene(task.data, camera=cam_name)
                    resized = self.resize([self.renderer.render().copy()])[0]
                    if history is not None:
                        buf = history[t_idx][c_idx]
                        if not buf:
                            for _ in range(buf.maxlen or num_hist):
                                buf.append(resized)
                        else:
                            buf.append(resized)
                        end = len(buf) - 1
                        cam_imgs.extend(buf[max(0, end - (num_hist - 1 - j) * hist_stride)] for j in range(num_hist))
                    else:
                        cam_imgs.extend([resized] * num_hist)
                per_task.append(np.stack(cam_imgs, axis=0))
            images = torch.from_numpy(np.stack(per_task, axis=0)).to(self.device)
        else:
            images = torch.from_numpy(self.resize(frames)).to(self.device)
        num_state_hist = max(1, int(getattr(self.trunk, "num_states", 1)))
        if num_state_hist > 1:
            per_task_states = []
            for t_idx, task in enumerate(tasks):
                st_now = task.state()
                if state_history is not None:
                    sbuf = state_history[t_idx]
                    if not sbuf:
                        for _ in range(sbuf.maxlen or num_state_hist):
                            sbuf.append(st_now)
                    else:
                        sbuf.append(st_now)
                    end = len(sbuf) - 1
                    sampled = [sbuf[max(0, end - (num_state_hist - 1 - j) * hist_stride)] for j in range(num_state_hist)]
                    per_task_states.append(np.stack(sampled, axis=0))
                else:
                    per_task_states.append(np.stack([st_now] * num_state_hist, axis=0))
            states = torch.from_numpy(np.stack(per_task_states, axis=0)).to(self.device)
        else:
            states = torch.from_numpy(np.stack([task.state() for task in tasks])).to(self.device)
        batch_size = images.size(0)
        dev_type = torch.device(self.device).type
        chunk_size = (
            1
            if (dev_type == "mps" and images.size(1) > 1)
            else (2 if (dev_type == "cuda" and images.size(1) > 4 and batch_size > 2) else batch_size)
        )
        if chunk_size >= batch_size:
            feats = self.trunk(images, states).cpu()
        else:
            feats_list = [
                self.trunk(images[i : i + chunk_size], states[i : i + chunk_size]).cpu()
                for i in range(0, batch_size, chunk_size)
            ]
            feats = torch.cat(feats_list, dim=0)
        empty_cache(self.device)
        return frames, feats

    def collect(
        self,
        actor: torch.nn.Module,
        seeds: list[int],
        explore: bool,
        noise_seeds: list[int] | None = None,
        gripper_offset: tuple[float, float, float] | None = None,
    ) -> list[JudgedEpisode]:
        """One episode per seed; ``explore`` samples actions, otherwise the mean is used."""
        while len(self.tasks) < len(seeds):
            self.tasks.append(self.task_builder())
        tasks = self.tasks[: len(seeds)]
        effective_offset = self.default_gripper_offset if gripper_offset is None else gripper_offset
        has_offset = any(abs(float(v)) > 1e-6 for v in effective_offset)
        for task, seed in zip(tasks, seeds):
            task.reset(seed)
            if has_offset:
                task.apply_gripper_offset(effective_offset)
        # Separate RNG seed list allows GRPO to draw distinct trajectories for identical prompt seeds.
        rng_seeds = noise_seeds if noise_seeds is not None else seeds
        noise = [torch.Generator().manual_seed(s) for s in rng_seeds]
        steps = tasks[0].max_steps

        # 1. Play every episode side by side.
        num_cams = max(1, int(getattr(self.trunk.model_config, "num_cameras", 1)))
        num_hist = max(1, int(getattr(self.trunk, "num_sample_frames", 1)))
        num_state_hist = max(1, int(getattr(self.trunk, "num_states", 1)))
        hist_h = getattr(self.trunk.model_config, "history_horizon_seconds", None)
        env_cfg = getattr(getattr(tasks[0], "env", None), "config", None)
        policy_dt = float(getattr(env_cfg, "policy_dt", 0.1))
        hist_stride = (
            max(1, int(round(float(hist_h) / (max(1e-6, policy_dt) * max(1, num_hist - 1)))))
            if (num_hist > 1 and hist_h is not None and float(hist_h) > 0)
            else 1
        )
        img_buf_len = (max(1, num_hist) - 1) * hist_stride + 1
        state_buf_len = (max(1, num_state_hist) - 1) * hist_stride + 1
        history = [
            [deque(maxlen=img_buf_len) for _ in range(num_cams)]
            for _ in range(len(tasks))
        ]
        state_history = [deque(maxlen=state_buf_len) for _ in range(len(tasks))]
        actor_device = next(actor.parameters()).device
        def _phase(name: str):
            return self.gpu_monitor.phase(name) if self.gpu_monitor is not None else nullcontext()

        with _phase("rl_rollout_env"):
            start_frames, features = self._observe(tasks, history, state_history)
            obs, actions, log_probs, lifts, looks, look_steps, qpos_steps, grasp_phis = [], [], [], [], [], [], [], []
            extras_steps: dict[str, list[torch.Tensor]] = {}
            use_grasp_shaping = (
                self.judge.__class__.__name__ == "SimHeightJudge"
                and hasattr(tasks[0], "env")
                and hasattr(tasks[0].env, "bar_qadr")
                and hasattr(tasks[0].env, "left")
                and hasattr(tasks[0].env, "right")
            )
            for step in range(steps):
                qpos_steps.append([task.data.qpos.copy() for task in tasks])
                with torch.no_grad():
                    if hasattr(actor, "sample_with_extras"):
                        action, log_prob, step_extras = actor.sample_with_extras(
                            features.to(actor_device),
                            explore=explore,
                            generators=noise,
                        )
                    else:
                        dist = actor.distribution(features.to(actor_device))
                        action = dist.mean
                        if explore:
                            draws = [torch.randn(action.shape[1], generator=g) for g in noise]
                            action = action + dist.stddev * torch.stack(draws).to(actor_device)
                        log_prob = dist.log_prob(action).sum(-1)
                        step_extras = {}
                action_cpu = action.detach().cpu()
                obs.append(features)
                actions.append(action_cpu)
                log_probs.append(log_prob.detach().cpu())
                for key, tensor in step_extras.items():
                    extras_steps.setdefault(key, []).append(tensor.detach().cpu())
                for task, one in zip(tasks, action_cpu.numpy()):
                    task.step(one)
                lifts.append([task.progress() for task in tasks])
                if use_grasp_shaping:
                    phis = []
                    for task in tasks:
                        env = task.env
                        bx, by, bz = env.data.qpos[env.bar_qadr : env.bar_qadr + 3]
                        l_id = env.model.site("left/gripper").id
                        r_id = env.model.site("right/gripper").id
                        d_left = float(np.linalg.norm(env.data.site_xpos[l_id] - np.array([-0.055 + bx, by, bz])))
                        d_right = float(np.linalg.norm(env.data.site_xpos[r_id] - np.array([0.055 + bx, by, bz])))
                        approach = 0.5 * (float(np.exp(-10.0 * d_left)) + float(np.exp(-10.0 * d_right)))
                        if d_left < 0.025 and d_right < 0.025:
                            opened = float(env.scene.gripper_open)
                            closed = float(env.scene.gripper_closed)
                            denom = max(1e-6, opened - closed)
                            l_close = float(np.clip((opened - env.data.ctrl[env.left.grip]) / denom, 0.0, 1.0))
                            r_close = float(np.clip((opened - env.data.ctrl[env.right.grip]) / denom, 0.0, 1.0))
                            approach = approach + 0.5 * 0.5 * (l_close + r_close)
                        phis.append(approach)
                    grasp_phis.append(phis)
                frames, features = self._observe(tasks, history, state_history)
                if (step + 1) % self.every_steps == 0 or step == steps - 1:
                    looks.append(frames)
                    look_steps.append(step)

        # 2. Judge all looks at once (one VLM batch is much faster than one image at a time).
        obs_t, act_t = torch.stack(obs, 1).numpy(), torch.stack(actions, 1).numpy()
        log_prob_t = torch.stack(log_probs, 1).numpy()
        extras_t = {key: torch.stack(vals, 1).numpy() for key, vals in extras_steps.items()}
        lift_t = np.array(lifts, np.float32).T  # [n, T]
        judged = [look[i] for i in range(len(tasks)) for look in looks]
        judged_lifts = [float(lift_t[i, s]) for i in range(len(tasks)) for s in look_steps]
        with _phase("rl_vlm_judge"):
            has_ref = hasattr(self.judge, "set_reference_frames")
            if has_ref:
                refs = [start_frames[i] for i in range(len(tasks)) for _ in look_steps]
                self.judge.set_reference_frames(refs)
            try:
                scores = self.judge.score(judged, judged_lifts).reshape(len(tasks), len(look_steps))
            finally:
                if has_ref:
                    self.judge.set_reference_frames(None)

        # 3. Shape look scores if configured, and spread each score over the steps it covers.
        blocks = np.diff([-1, *look_steps])
        episodes = []
        for i, task in enumerate(tasks):
            shaped = scores[i] - self.baseline_score
            if self.progress_weight > 0 and len(scores[i]) > 1:
                deltas = np.concatenate([[0.0], np.diff(scores[i])])
                shaped = shaped + self.progress_weight * deltas
            ep_reward = np.repeat(shaped, blocks).astype(np.float32)
            if use_grasp_shaping and grasp_phis:
                phi = np.asarray([row[i] for row in grasp_phis], dtype=np.float32)
                phi_delta = np.maximum(0.0, np.diff(phi, prepend=phi[0]))
                # Dense grasp-approach shaping guides SimHeightJudge exploration without altering lifts/scores.
                ep_reward = ep_reward + (0.04 * phi + 0.08 * phi_delta).astype(np.float32)
            episodes.append(
                JudgedEpisode(
                    obs=obs_t[i],
                    last_obs=features[i].numpy(),
                    act=act_t[i],
                    log_prob=log_prob_t[i],
                    reward=ep_reward,
                    terminated=False,  # time ran out: the critic's last value still counts
                    extras={key: arr[i] for key, arr in extras_t.items()},
                    lifts=lift_t[i],
                    scores=scores[i],
                    score_steps=np.array(look_steps),
                    frames=np.stack([look[i] for look in looks]),
                    success_height=task.success_threshold,
                    positions=np.stack([row[i] for row in qpos_steps]),
                )
            )
        return episodes

    def close(self) -> None:
        """Free the renderer."""
        self.renderer.close()
