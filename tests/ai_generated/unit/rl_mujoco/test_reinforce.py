import pytest
import torch

from Halo_VLA.rl.mujoco.algorithms.reinforce import REINFORCE, REINFORCEConfig
from Halo_VLA.rl.mujoco.algorithms.reinforce.reinforce import episode_returns
from Halo_VLA.rl.mujoco.config import NetworkConfig
from Halo_VLA.rl.mujoco.networks import GaussianPolicy
from Halo_VLA.rl.mujoco.rollout import Episode


def episode(rewards, action=0.5, seed=0):
    n = len(rewards)
    return Episode(
        torch.zeros(n, 1),
        torch.full((n, 1), action),
        torch.zeros(n),
        torch.tensor(rewards, dtype=torch.float32),
        seed,
        True,
        False,
    )


def test_reward_to_go_versus_whole_episode_return():
    e = episode([1.0, 1.0, 1.0])
    torch.testing.assert_close(episode_returns(e, 0.5, True), torch.tensor([1.75, 1.5, 1.0]))
    torch.testing.assert_close(episode_returns(e, 0.5, False), torch.tensor([1.75, 1.75, 1.75]))


@pytest.mark.parametrize("baseline", ["none", "moving_average"])
def test_better_actions_become_more_likely(baseline):
    torch.manual_seed(0)
    network = NetworkConfig(policy_hidden=[4], policy_output_gain=1.0)
    policy = GaussianPolicy(1, 1, network)
    config = REINFORCEConfig(type="reinforce", baseline=baseline, policy_lr=0.05)
    algorithm = REINFORCE(config, policy, None, "cpu")
    assert not REINFORCE.needs_value(config) and REINFORCE.needs_value(
        REINFORCEConfig(type="reinforce")
    )
    before = float(policy.mean(torch.zeros(1, 1)))
    algorithm.update([episode([1.0, 1.0], action=1.0), episode([-1.0, -1.0], action=-1.0)])
    assert float(policy.mean(torch.zeros(1, 1))) > before
    assert algorithm.episode_seeds(7)[:2] == [7, 8]
