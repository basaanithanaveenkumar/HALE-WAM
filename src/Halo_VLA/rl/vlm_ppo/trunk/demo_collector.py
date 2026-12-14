"""Plays the scripted expert and records what the policy would see."""

from __future__ import annotations

import numpy as np
from loguru import logger

from Halo_VLA.exceptions import ModelStateError
from Halo_VLA.rl.vlm_ppo.config.pretrain_config import PretrainConfig
from Halo_VLA.rl.vlm_ppo.task.lift_expert import LiftExpert
from Halo_VLA.rl.vlm_ppo.task.lift_task import LiftTask
from Halo_VLA.rl.vlm_ppo.trunk.demonstrations import Demonstrations
from Halo_VLA.rl.vlm_ppo.trunk.image_resizer import ImageResizer


class DemoCollector:
    """One demonstration per seed. The label is the clean expert action, the executed one is
    noisy, so the clone also sees how to recover."""

    def __init__(self, task: LiftTask, resize: ImageResizer, config: PretrainConfig) -> None:
        self.task, self.resize, self.config = task, resize, config

    def collect(self) -> Demonstrations:
        """Raises :class:`ModelStateError` when the expert cannot reach the bar in any episode."""
        cfg, env = self.config, self.task.env
        rng = np.random.default_rng(cfg.seed)
        renderer = self.task.new_renderer()
        images, states, actions, lifts = [], [], [], []
        for episode in range(cfg.episodes):
            self.task.reset(cfg.seed + episode)
            try:
                expert = LiftExpert(env, env.start_offset, cfg.demo_lift)
            except ModelStateError as error:
                logger.warning("demo {} skipped: {}", episode, error)
                continue
            for step in range(self.task.config.max_steps):
                target = expert.control_at((step + 1) * env.config.policy_dt)
                action = np.clip((target - env.data.ctrl) / env.action_scale, -1, 1)
                images.append(self.resize([self.task.render(renderer)])[0])
                states.append(self.task.state())
                actions.append(action.astype(np.float32))
                self.task.step(action + cfg.noise * rng.standard_normal(action.shape))
            lifts.append(self.task.lift())
            if (episode + 1) % 25 == 0:
                logger.info("demos {}/{}", episode + 1, cfg.episodes)
        renderer.close()
        if not images:
            raise ModelStateError("the expert produced no demonstration")
        logger.info("{} demos, mean final lift {:.3f} m", len(lifts), float(np.mean(lifts)))
        return Demonstrations(np.stack(images), np.stack(states), np.stack(actions))
