"""Plays the scripted expert and records what the policy would see."""

from __future__ import annotations

import numpy as np
from loguru import logger

from Navik_VLA.core.exceptions import ModelStateError
from Navik_VLA.rl.bc.demonstrations import Demonstrations
from Navik_VLA.rl.config.pretrain_config import PretrainConfig
from Navik_VLA.rl.policy.image_resizer import ImageResizer
from Navik_VLA.simulation.tasks.manipulation_task import ManipulationTask


class DemoCollector:
    """One demonstration per seed. The label is the clean expert action, the executed one is
    noisy, so the clone also sees how to recover."""

    def __init__(self, task: ManipulationTask, resize: ImageResizer, config: PretrainConfig) -> None:
        self.task, self.resize, self.config = task, resize, config

    def collect(self) -> Demonstrations:
        """Raises :class:`ModelStateError` when the expert cannot reach the bar in any episode."""
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        renderer = self.task.new_renderer()
        images, states, actions, progresses = [], [], [], []
        for episode in range(cfg.episodes):
            self.task.reset(cfg.seed + episode)
            try:
                self.task.prepare_expert(cfg.demo_lift)
            except ModelStateError as error:
                logger.warning("demo {} skipped: {}", episode, error)
                continue
            for step in range(self.task.max_steps):
                action = self.task.expert_action(step)
                images.append(self.resize([self.task.render(renderer)])[0])
                states.append(self.task.state())
                actions.append(action.astype(np.float32))
                self.task.step(action + cfg.noise * rng.standard_normal(action.shape))
            progresses.append(self.task.progress())
            if (episode + 1) % 25 == 0:
                logger.info("demos {}/{}", episode + 1, cfg.episodes)
        renderer.close()
        if not images:
            raise ModelStateError("the expert produced no demonstration")
        logger.info("{} demos, mean final progress {:.3f}", len(progresses), float(np.mean(progresses)))
        return Demonstrations(np.stack(images), np.stack(states), np.stack(actions))
