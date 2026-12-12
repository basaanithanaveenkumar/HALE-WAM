import torch

from Halo_VLA.rl.mujoco.algorithms.grpo import GRPO, GRPOConfig
from Halo_VLA.rl.mujoco.algorithms.grpo.group_advantage import group_advantages
from Halo_VLA.rl.mujoco.config import NetworkConfig
from Halo_VLA.rl.mujoco.networks import GaussianPolicy
from Halo_VLA.rl.mujoco.rollout import Episode


def episode(rewards, action=0.0, seed=0):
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


def test_outcome_advantage_is_the_group_z_score_on_every_step():
    group = [episode([1.0, 1.0]), episode([3.0]), episode([2.0, 0.0, 0.0])]
    advantages = group_advantages(group, 1.0, "outcome", True, 1e-6)
    # returns 2, 3, 2 -> mean 7/3, sample std 0.577
    expected = (torch.tensor([2.0, 3.0, 2.0]) - 7 / 3) / torch.tensor([2.0, 3.0, 2.0]).std()
    assert [len(a) for a in advantages] == [2, 1, 3]
    torch.testing.assert_close(
        torch.stack([a[0] for a in advantages]), expected, rtol=1e-4, atol=1e-5
    )
    assert torch.all(advantages[0] == advantages[0][0])


def test_process_advantage_sums_normalised_rewards_from_each_step():
    group = [episode([1.0, 3.0]), episode([2.0, 2.0])]
    advantages = group_advantages(group, 1.0, "process", False, 1e-6)
    # rewards minus the group mean (2), then summed from each step on
    torch.testing.assert_close(advantages[0], torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(advantages[1], torch.tensor([0.0, 0.0]))


def test_groups_share_seeds_and_better_episodes_become_more_likely():
    torch.manual_seed(0)
    policy = GaussianPolicy(1, 1, NetworkConfig(policy_hidden=[4], policy_output_gain=1.0))
    grpo = GRPO(
        GRPOConfig(
            type="grpo", group_size=2, groups_per_update=2, kl_coef=0.1, reference_update_every=1
        ),
        policy,
        None,
        "cpu",
    )
    assert grpo.episode_seeds(10) == [10, 10, 11, 11]
    before = float(policy.mean(torch.zeros(1, 1)))
    metrics = grpo.update([episode([1.0], 1.0, seed=10), episode([0.0], -1.0, seed=10)])
    assert float(policy.mean(torch.zeros(1, 1))) > before
    assert metrics["kl_to_reference"] >= 0
    torch.testing.assert_close(grpo.reference.log_std, policy.log_std)  # refreshed after 1 update
