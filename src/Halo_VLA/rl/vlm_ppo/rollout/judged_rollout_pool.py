"""Runs a batch of episodes in lock-step and has a judge reward them."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from Halo_VLA.rl.vlm_ppo.reward.reward_judge import RewardJudge
from Halo_VLA.rl.vlm_ppo.rollout.judged_episode import JudgedEpisode
from Halo_VLA.rl.vlm_ppo.task.lift_task import LiftTask
from Halo_VLA.rl.vlm_ppo.trunk.hale_trunk import HaleTrunk
from Halo_VLA.rl.vlm_ppo.trunk.image_resizer import ImageResizer


class JudgedRolloutPool:
    """Has the same ``collect`` as :class:`RolloutPool`, so :class:`PPOTrainer` can use it.

    The observation stored for PPO is the frozen trunk's feature vector, so the trunk runs once
    per environment step and never again during the updates.

    Args:
        task_builder: makes one independent :class:`LiftTask` per parallel episode.
        trunk: frozen feature extractor, already on ``device``.
        judge: gives the reward.
        every_steps: the judge looks after every this many steps; its score is the reward of
            each step since its previous look.
    """

    def __init__(
        self,
        task_builder: Callable[[], LiftTask],
        trunk: HaleTrunk,
        judge: RewardJudge,
        every_steps: int,
        device: str,
    ) -> None:
        self.task_builder, self.trunk, self.judge = task_builder, trunk, judge
        self.every_steps, self.device = every_steps, device
        self.tasks: list[LiftTask] = [task_builder()]
        self.renderer = self.tasks[0].new_renderer()
        self.resize = ImageResizer(trunk.model_config.img_size)

    @torch.no_grad()
    def _observe(self, tasks: list[LiftTask]) -> tuple[list[np.ndarray], torch.Tensor]:
        """Camera frames and trunk features ``[n, F]`` of the running episodes."""
        frames = [task.render(self.renderer) for task in tasks]
        images = torch.from_numpy(self.resize(frames)).to(self.device)
        states = torch.from_numpy(np.stack([task.state() for task in tasks])).to(self.device)
        return frames, self.trunk(images, states).cpu()

    def collect(
        self, actor: torch.nn.Module, seeds: list[int], explore: bool
    ) -> list[JudgedEpisode]:
        """One episode per seed; ``explore`` samples actions, otherwise the mean is used."""
        while len(self.tasks) < len(seeds):
            self.tasks.append(self.task_builder())
        tasks = self.tasks[: len(seeds)]
        for task, seed in zip(tasks, seeds):
            task.reset(seed)
        # One generator per episode, so a seed gives the same noise in any batch size.
        noise = [torch.Generator().manual_seed(seed) for seed in seeds]
        steps = tasks[0].config.max_steps

        # 1. Play every episode side by side.
        _, features = self._observe(tasks)
        obs, actions, log_probs, lifts, looks, look_steps = [], [], [], [], [], []
        for step in range(steps):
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
            lifts.append([task.lift() for task in tasks])
            frames, features = self._observe(tasks)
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

        # 3. Spread each score over the steps it covers.
        blocks = np.diff([-1, *look_steps])
        episodes = []
        for i, task in enumerate(tasks):
            episodes.append(
                JudgedEpisode(
                    obs=obs_t[i],
                    last_obs=features[i].numpy(),
                    act=act_t[i],
                    log_prob=log_prob_t[i],
                    reward=np.repeat(scores[i], blocks).astype(np.float32),
                    terminated=False,  # time ran out: the critic's last value still counts
                    lifts=lift_t[i],
                    scores=scores[i],
                    score_steps=np.array(look_steps),
                    frames=np.stack([look[i] for look in looks]),
                    success_height=task.config.success_height,
                )
            )
        return episodes

    def close(self) -> None:
        """Free the renderer."""
        self.renderer.close()
