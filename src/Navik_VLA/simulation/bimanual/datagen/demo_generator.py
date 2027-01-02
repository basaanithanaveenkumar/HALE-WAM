"""Runs the scripted expert in simulation and keeps the successful episodes."""

from __future__ import annotations

import numpy as np
from loguru import logger

from Navik_VLA.core.exceptions import ModelStateError
from Navik_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Navik_VLA.simulation.bimanual.datagen.demo_dataset import DemoDataset
from Navik_VLA.simulation.bimanual.datagen.scripted_expert import ScriptedExpert
from Navik_VLA.simulation.config.datagen_config import DatagenConfig


class DemoGenerator:
    """Collects behaviour-cloning data.

    Half of the executed actions get noise while the recorded label stays the expert's clean
    action (DART), so the data also shows how to recover from a mistake.
    """

    def __init__(self, env: BimanualEnv, config: DatagenConfig) -> None:
        self.env = env
        self.config = config

    def generate(self) -> DemoDataset:
        """Collect ``config.episodes`` successful demos.

        Raises:
            ModelStateError: when the expert fails too often to reach that number.
        """
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        observations, actions, lengths = [], [], []
        limit = cfg.episodes * cfg.max_attempts_per_demo
        clipped = 0
        for attempt in range(1, limit + 1):
            success, obs, act, episode_clipped = self._episode(rng)
            clipped += episode_clipped
            if success:
                observations += obs
                actions += act
                lengths.append(len(obs))
                if len(lengths) % 25 == 0 or len(lengths) == cfg.episodes:
                    logger.info("demos kept {}/{} after {} attempts", len(lengths), cfg.episodes, attempt)
            if len(lengths) == cfg.episodes:
                logger.info("{} samples, mean episode {:.0f} steps, {} clipped action steps",
                            len(observations), np.mean(lengths), clipped)
                return DemoDataset(np.array(observations), np.array(actions, dtype=np.float32),
                                   np.array(lengths))
        raise ModelStateError(f"expert succeeded only {len(lengths)} times in {limit} attempts")

    def _episode(self, rng: np.random.Generator) -> tuple[bool, list, list, int]:
        env = self.env
        obs = env.reset(rng)
        expert = ScriptedExpert(env, env.start_offset)
        observations, actions, clipped, reward = [], [], 0, 0.0
        for step in range(env.config.max_steps):
            raw = (expert.control_at((step + 1) * env.config.policy_dt) - env.data.ctrl) / env.action_scale
            clipped += int(np.abs(raw).max() > 1)
            action = np.clip(raw, -1, 1)
            observations.append(obs)
            actions.append(action)
            noisy = action + self.config.noise * rng.standard_normal(env.ACT_DIM) * (rng.random() < 0.5)
            obs, reward, done, truncated = env.step(noisy)
            if done or truncated:
                break
        return reward > 0, observations, actions, clipped
