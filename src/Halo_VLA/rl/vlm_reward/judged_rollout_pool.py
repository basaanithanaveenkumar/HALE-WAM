"""Runs a batch of episodes in lock-step and has a judge reward them."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable

import numpy as np
import torch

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
    ) -> None:
        self.task_builder, self.trunk, self.judge = task_builder, trunk, judge
        self.every_steps, self.device = every_steps, device
        self.baseline_score, self.progress_weight = baseline_score, progress_weight
        self.tasks: list[ManipulationTask] = [task_builder()]
        self.renderer = self.tasks[0].new_renderer()
        self.resize = ImageResizer(trunk.model_config.img_size)

    @torch.no_grad()
    def _observe(
        self,
        tasks: list[ManipulationTask],
        history: list[list[deque[np.ndarray]]] | None = None,
    ) -> tuple[list[np.ndarray], torch.Tensor]:
        """Camera frames and trunk features ``[n, F]`` of the running episodes."""
        frames = [task.render(self.renderer) for task in tasks]
        num_cams = max(1, int(getattr(self.trunk.model_config, "num_cameras", 1)))
        num_hist = max(1, int(getattr(self.trunk, "num_sample_frames", 1)))
        cam_names = (
            ["overhead_cam", "wrist_cam_left", "wrist_cam_right"][:num_cams]
            if num_cams > 1
            else [tasks[0].camera_names[0]]
        )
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
                            for _ in range(num_hist):
                                buf.append(resized)
                        else:
                            buf.append(resized)
                        cam_imgs.extend(buf)
                    else:
                        cam_imgs.extend([resized] * num_hist)
                per_task.append(np.stack(cam_imgs, axis=0))
            images = torch.from_numpy(np.stack(per_task, axis=0)).to(self.device)
        else:
            images = torch.from_numpy(self.resize(frames)).to(self.device)
        states = torch.from_numpy(np.stack([task.state() for task in tasks])).to(self.device)
        batch_size = images.size(0)
        chunk_size = 1 if (torch.device(self.device).type == "mps" and images.size(1) > 1) else batch_size
        if chunk_size >= batch_size:
            feats = self.trunk(images, states).cpu()
        else:
            feats_list = [
                self.trunk(images[i : i + chunk_size], states[i : i + chunk_size]).cpu()
                for i in range(0, batch_size, chunk_size)
            ]
            feats = torch.cat(feats_list, dim=0)
        if torch.device(self.device).type == "mps":
            torch.mps.empty_cache()
        return frames, feats

    def collect(
        self,
        actor: torch.nn.Module,
        seeds: list[int],
        explore: bool,
        noise_seeds: list[int] | None = None,
    ) -> list[JudgedEpisode]:
        """One episode per seed; ``explore`` samples actions, otherwise the mean is used."""
        while len(self.tasks) < len(seeds):
            self.tasks.append(self.task_builder())
        tasks = self.tasks[: len(seeds)]
        for task, seed in zip(tasks, seeds):
            task.reset(seed)
        # Separate RNG seed list allows GRPO to draw distinct trajectories for identical prompt seeds.
        rng_seeds = noise_seeds if noise_seeds is not None else seeds
        noise = [torch.Generator().manual_seed(s) for s in rng_seeds]
        steps = tasks[0].max_steps

        # 1. Play every episode side by side.
        num_cams = max(1, int(getattr(self.trunk.model_config, "num_cameras", 1)))
        num_hist = max(1, int(getattr(self.trunk, "num_sample_frames", 1)))
        history = [
            [deque(maxlen=num_hist) for _ in range(num_cams)]
            for _ in range(len(tasks))
        ]
        _, features = self._observe(tasks, history)
        obs, actions, log_probs, lifts, looks, look_steps, qpos_steps = [], [], [], [], [], [], []
        for step in range(steps):
            qpos_steps.append([task.data.qpos.copy() for task in tasks])
            with torch.no_grad():
                dist = actor.distribution(features)
                action = dist.mean
                if explore:
                    draws = [torch.randn(action.shape[1], generator=g) for g in noise]
                    action = action + dist.stddev * torch.stack(draws)
                log_prob = dist.log_prob(action).sum(-1)
            obs.append(features)
            actions.append(action)
            log_probs.append(log_prob)
            for task, one in zip(tasks, action.numpy()):
                task.step(one)
            lifts.append([task.progress() for task in tasks])
            frames, features = self._observe(tasks, history)
            if (step + 1) % self.every_steps == 0 or step == steps - 1:
                looks.append(frames)
                look_steps.append(step)

        # 2. Judge all looks at once (one VLM batch is much faster than one image at a time).
        obs_t, act_t = torch.stack(obs, 1).numpy(), torch.stack(actions, 1).numpy()
        log_prob_t = torch.stack(log_probs, 1).numpy()
        lift_t = np.array(lifts, np.float32).T  # [n, T]
        judged = [look[i] for i in range(len(tasks)) for look in looks]
        judged_lifts = [float(lift_t[i, s]) for i in range(len(tasks)) for s in look_steps]
        scores = self.judge.score(judged, judged_lifts).reshape(len(tasks), len(look_steps))

        # 3. Shape look scores if configured, and spread each score over the steps it covers.
        blocks = np.diff([-1, *look_steps])
        episodes = []
        for i, task in enumerate(tasks):
            shaped = scores[i] - self.baseline_score
            if self.progress_weight > 0 and len(scores[i]) > 1:
                deltas = np.concatenate([[0.0], np.diff(scores[i])])
                shaped = shaped + self.progress_weight * deltas
            episodes.append(
                JudgedEpisode(
                    obs=obs_t[i],
                    last_obs=features[i].numpy(),
                    act=act_t[i],
                    log_prob=log_prob_t[i],
                    reward=np.repeat(shaped, blocks).astype(np.float32),
                    terminated=False,  # time ran out: the critic's last value still counts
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
