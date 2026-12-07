"""GAE on hand-checkable episodes."""

import numpy as np

from Halo_VLA.rl.bimanual.ppo.advantage_estimator import AdvantageEstimator


def test_terminated_episode_ignores_last_value():
    advantage, target = AdvantageEstimator(gamma=0.5, lam=1.0).estimate(
        np.array([0.0, 1.0]), np.array([0.0, 0.0, 9.0]), terminated=True
    )
    np.testing.assert_allclose(advantage, [0.5, 1.0])
    np.testing.assert_allclose(target, [0.5, 1.0])


def test_truncated_episode_bootstraps():
    advantage, _ = AdvantageEstimator(gamma=0.5, lam=1.0).estimate(
        np.array([0.0]), np.array([0.0, 4.0]), terminated=False
    )
    np.testing.assert_allclose(advantage, [2.0])
