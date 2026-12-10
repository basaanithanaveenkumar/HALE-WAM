import numpy as np

from Halo_VLA.rl.mujoco.normalization import ObservationNormalizer, RewardScaler, RunningMeanStd


def test_running_statistics_equal_numpy_over_all_batches():
    data = np.random.default_rng(0).normal(3.0, 2.0, (300, 4))
    stats = RunningMeanStd((4,))
    for batch in np.split(data, [7, 100, 101]):
        stats.update(batch)
    np.testing.assert_allclose(stats.mean, data.mean(0), rtol=1e-5)
    np.testing.assert_allclose(stats.var, data.var(0), rtol=1e-4)


def test_observation_normalizer_learns_only_when_asked_and_clips():
    normalizer = ObservationNormalizer(1, clip=2.0)
    normalizer(np.array([[0.0], [2.0]]), update=True)
    before = normalizer.stats.count
    out = normalizer(np.array([[100.0]]))
    assert normalizer.stats.count == before and out[0, 0] == 2.0
    assert ObservationNormalizer(1, enabled=False)(np.array([[7.0]]))[0, 0] == 7.0


def test_reward_scaler_divides_without_shifting_and_restarts_ended_returns():
    scaler = RewardScaler(2, gamma=0.5)
    for _ in range(50):
        out = scaler(np.array([4.0, 4.0]), np.array([True, False]))
    assert np.all(out > 0)  # scaled, never shifted below zero
    np.testing.assert_allclose(scaler._returns, [0.0, 8.0], rtol=1e-6)
