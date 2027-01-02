"""The training loop shared by every algorithm."""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from loguru import logger

import Navik_VLA.rl.algorithms  # noqa: F401  (registers every algorithm)
import Navik_VLA.simulation.mujoco  # noqa: F401  (registers every backend)
from Navik_VLA.core.device import resolve_device
from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.rl.algorithms.on_policy_algorithm import OnPolicyAlgorithm
from Navik_VLA.rl.config.rl_config import RLConfig
from Navik_VLA.rl.normalization.observation_normalizer import ObservationNormalizer
from Navik_VLA.rl.normalization.reward_scaler import RewardScaler
from Navik_VLA.rl.pipelines.mujoco_rl_evaluator import Evaluator
from Navik_VLA.rl.pipelines.rl_checkpoint import RLCheckpoint
from Navik_VLA.rl.pipelines.run_logger import RunLogger
from Navik_VLA.rl.policy.gaussian_policy import GaussianPolicy
from Navik_VLA.rl.policy.value_network import ValueNetwork
from Navik_VLA.rl.registry import ALGORITHMS
from Navik_VLA.rl.rollout.episode_collector import EpisodeCollector
from Navik_VLA.rl.rollout.step_collector import StepCollector
from Navik_VLA.simulation.mujoco.env_pool import EnvPool
from Navik_VLA.simulation.mujoco.registry import ENV_BACKENDS
from Navik_VLA.metrics.diagnostics.param_count import log_module_parameters

#: episodes averaged in the logged training return
RETURN_WINDOW = 20


class Trainer:
    """Collect, update, log, evaluate and save until ``train.total_steps`` environment steps.

    ``output_dir`` gets ``metrics.jsonl``, ``tb/``, ``checkpoint.pt`` (latest) and
    ``final.pt``; :meth:`train` returns the last evaluation.
    """

    def __init__(self, config: RLConfig) -> None:
        self.config = config
        train = config.train
        torch.manual_seed(train.seed)
        np.random.seed(train.seed)
        torch.set_num_threads(train.torch_threads)
        self.device = resolve_device(train.device)

        # 1. Algorithm class and its validated settings.
        kind = config.algorithm.get("type")
        if kind not in ALGORITHMS:
            raise NavikVLAConfigError(
                f"algorithm.type is {kind!r}; registered algorithms: {sorted(ALGORITHMS)}"
            )
        algorithm_class: type[OnPolicyAlgorithm] = ALGORITHMS.get(kind)
        settings = algorithm_class.config_class.model_validate(config.algorithm)

        # 2. Environments and networks.
        if config.env.backend not in ENV_BACKENDS:
            raise NavikVLAConfigError(
                f"env.backend is {config.env.backend!r}; choose from {sorted(ENV_BACKENDS)}"
            )
        self.builder = ENV_BACKENDS.get(config.env.backend)(config.env)
        envs = [self.builder.build() for _ in range(config.env.num_envs)]
        self.pool = EnvPool(envs, seed=train.seed * 1000)
        sizes = self.pool.observation_size, self.pool.action_size
        self.policy = GaussianPolicy(*sizes, config.network).to(self.device)
        log_module_parameters(self.policy, model_name="GaussianPolicy (RL)", logger_fn=logger)
        self.value = None
        if algorithm_class.needs_value(settings):
            self.value = ValueNetwork(sizes[0], config.network).to(self.device)
            log_module_parameters(self.value, model_name="ValueNetwork (RL)", logger_fn=logger)
        self.algorithm = algorithm_class(settings, self.policy, self.value, self.device)
        self.normalizer = ObservationNormalizer(
            sizes[0], config.env.clip_observation, config.env.normalize_observation
        )

        # 3. Collector for the algorithm's kind of experience.
        if algorithm_class.collection == "steps":
            scaler = RewardScaler(
                len(envs), settings.gamma, config.env.clip_reward, config.env.normalize_reward
            )
            self.collector = StepCollector(
                self.pool,
                self.policy,
                self.value,
                self.normalizer,
                scaler,
                self.algorithm.steps_per_env,
                self.device,
            )
        else:
            self.collector = EpisodeCollector(envs, self.policy, self.normalizer, self.device)
        self.evaluator = Evaluator(self.builder, train.eval_episodes)
        self.output_dir = Path(train.output_dir)
        self._initial_lrs = [
            [group["lr"] for group in o.param_groups] for o in self.algorithm.optimizers
        ]
        logger.info(
            "{} on {} ({}): obs {}, actions {}, {} env(s)",
            kind,
            config.env.id,
            config.env.backend,
            *sizes,
            len(envs),
        )

    def act(self, observation: np.ndarray) -> np.ndarray:
        """The trained behaviour: the policy's mean action."""
        seen = torch.as_tensor(self.normalizer(observation[None]), device=self.device)
        return self.policy.act(seen, deterministic=True)[0][0].cpu().numpy()

    def train(self) -> dict[str, float]:
        train = self.config.train
        run_logger = RunLogger(self.output_dir, train.tensorboard)
        recent: deque[dict] = deque(maxlen=RETURN_WINDOW)
        steps, updates, next_seed = 0, 0, train.seed * 1_000_000
        next_eval, next_save = train.eval_every_steps, train.checkpoint_every_steps
        started = time.perf_counter()
        try:
            while steps < train.total_steps:
                self._schedule(steps / train.total_steps)
                # 1. Experience, then one update.
                if self.algorithm.collection == "steps":
                    batch = self.collector.collect()
                    collected, finished = batch.num_steps, self.pool.pop_finished()
                else:
                    seeds = self.algorithm.episode_seeds(next_seed)
                    next_seed += len(set(seeds))
                    batch = self.collector.collect(seeds)
                    collected = sum(e.length for e in batch)
                    finished = self.collector.pop_finished()
                metrics = self.algorithm.update(batch)
                steps, updates = steps + collected, updates + 1
                recent.extend(finished)

                # 2. Logs, evaluations and checkpoints at their intervals.
                if updates % train.log_every == 0:
                    if recent:
                        metrics["episode_return"] = float(np.mean([e["return"] for e in recent]))
                        metrics["episode_length"] = float(np.mean([e["length"] for e in recent]))
                    metrics["steps_per_second"] = steps / (time.perf_counter() - started)
                    run_logger.log("train", steps, metrics)
                if steps >= next_eval:
                    run_logger.log("eval", steps, self.evaluator.evaluate(self.act))
                    next_eval += train.eval_every_steps
                if steps >= next_save:
                    self.save(self.output_dir / "checkpoint.pt", steps)
                    next_save += train.checkpoint_every_steps

            final = self.evaluator.evaluate(self.act)
            run_logger.log("eval", steps, final)
            self.save(self.output_dir / "final.pt", steps)
            return final
        finally:
            run_logger.close()

    def save(self, path: Path, steps: int) -> None:
        RLCheckpoint.save(
            path,
            config=self.config.model_dump(),
            steps=steps,
            policy=self.policy.state_dict(),
            value=None if self.value is None else self.value.state_dict(),
            normalizer=self.normalizer.state_dict(),
            algorithm=self.algorithm.state_dict(),
        )

    def load(self, path: str | Path) -> int:
        """Restore networks, statistics and optimizers; returns the saved step count."""
        state = RLCheckpoint.load(path, str(self.device))
        self.policy.load_state_dict(state["policy"])
        if self.value is not None and state["value"] is not None:
            self.value.load_state_dict(state["value"])
        self.normalizer.load_state_dict(state["normalizer"])
        self.algorithm.load_state_dict(state["algorithm"])
        return int(state["steps"])

    def close(self) -> None:
        self.pool.close()
        self.evaluator.close()

    def _schedule(self, progress: float) -> None:
        """Linear schedule: every learning rate falls to 0 at the end of the run."""
        if self.config.train.lr_schedule != "linear":
            return
        for optimizer, initial in zip(self.algorithm.optimizers, self._initial_lrs, strict=True):
            for group, lr in zip(optimizer.param_groups, initial, strict=True):
                group["lr"] = lr * max(1.0 - progress, 0.0)
