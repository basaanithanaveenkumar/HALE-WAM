import numpy as np
import torch
from gymnasium.wrappers import TimeLimit

from Halo_VLA.rl.mujoco.config import NetworkConfig
from Halo_VLA.rl.mujoco.envs import EnvPool
from Halo_VLA.rl.mujoco.networks import GaussianPolicy, ValueNetwork
from Halo_VLA.rl.mujoco.normalization import ObservationNormalizer, RewardScaler
from Halo_VLA.rl.mujoco.rollout import EpisodeCollector, StepCollector

from .toy_env import CountingEnv

NETWORK = NetworkConfig(policy_hidden=[8], value_hidden=[8])


class StepValue(torch.nn.Module):
    """V(s) = s, so every value in a batch can be checked by hand."""

    def forward(self, observations):
        return observations[:, 0]


def test_pool_restarts_episodes_and_keeps_their_last_observation():
    pool = EnvPool([TimeLimit(CountingEnv(), 3), CountingEnv(terminal_at=2)], seed=0)
    pool.reset()
    steps = [pool.step(np.zeros((2, 2))) for _ in range(3)]
    assert steps[1].terminated.tolist() == [False, True]
    assert steps[1].final_observations[1, 0] == 2 and steps[1].observations[1, 0] == 0
    assert steps[2].truncated.tolist() == [True, False]
    assert [e["length"] for e in pool.pop_finished()] == [2, 3]


def test_step_collector_values_the_state_after_each_step():
    pool = EnvPool([TimeLimit(CountingEnv(), 3)], seed=0)
    normalizer = ObservationNormalizer(1, enabled=False)
    scaler = RewardScaler(1, 0.99, enabled=False)
    policy = GaussianPolicy(1, 2, NETWORK)
    batch = StepCollector(
        pool, policy, StepValue(), normalizer, scaler, 4, torch.device("cpu")
    ).collect()
    # observations 0,1,2 then a new episode at 0; step 3 (index 2) hit the time limit
    assert batch.observations[:, 0, 0].tolist() == [0, 1, 2, 0]
    assert batch.next_values[:, 0].tolist() == [1, 2, 3, 1]  # 3 = the last state, not the reset
    assert batch.episode_ends[:, 0].tolist() == [False, False, True, False]
    assert not batch.terminated.any() and batch.num_steps == 4


def test_episode_collector_plays_one_episode_per_seed_in_order():
    envs = [TimeLimit(CountingEnv(terminal_at=s), 10) for s in (2, 4)]
    collector = EpisodeCollector(
        envs,
        GaussianPolicy(1, 2, NETWORK),
        ObservationNormalizer(1, enabled=False),
        torch.device("cpu"),
    )
    episodes = collector.collect([5, 6, 7])
    assert [e.seed for e in episodes] == [5, 6, 7]
    assert [e.length for e in episodes] == [2, 4, 2]
    assert episodes[0].terminated and episodes[0].success and episodes[0].total_reward == 2
    assert len(collector.pop_finished()) == 3


def test_policy_mean_action_and_log_probability_shapes():
    policy = GaussianPolicy(3, 2, NETWORK)
    obs = torch.randn(5, 3)
    actions, log_probs = policy.act(obs, deterministic=True)
    torch.testing.assert_close(actions, policy.mean(obs))
    assert log_probs.shape == (5,) and ValueNetwork(3, NETWORK)(obs).shape == (5,)
