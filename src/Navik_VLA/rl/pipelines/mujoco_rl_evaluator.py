"""Average return of a fixed behaviour over a few episodes."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from Navik_VLA.simulation.mujoco.env_builder import EnvBuilder

#: evaluation episodes use seeds from here, far from the training seeds
EVAL_SEED_START = 1_000_000_000


class Evaluator:
    """Plays ``episodes`` episodes with ``act`` (raw observation -> action in ``[-1, 1]``).

    The same seeds are used every time, so two evaluations differ only by the behaviour.
    """

    def __init__(self, builder: EnvBuilder, episodes: int) -> None:
        self.env, self.episodes = builder.build(), episodes

    def evaluate(self, act: Callable[[np.ndarray], np.ndarray]) -> dict[str, float]:
        """``mean_return``, ``std_return``, ``mean_length`` and ``success_rate``."""
        returns, lengths, successes = [], [], []
        for number in range(self.episodes):
            observation, _ = self.env.reset(seed=EVAL_SEED_START + number)
            total, length, ended, info = 0.0, 0, False, {}
            while not ended:
                observation, reward, terminated, truncated, info = self.env.step(act(observation))
                total, length, ended = total + float(reward), length + 1, terminated or truncated
            returns.append(total)
            lengths.append(length)
            successes.append(bool(info.get("is_success", False)))
        return {
            "mean_return": float(np.mean(returns)),
            "std_return": float(np.std(returns)),
            "mean_length": float(np.mean(lengths)),
            "success_rate": float(np.mean(successes)),
        }

    def close(self) -> None:
        self.env.close()
