import torch

from Halo_VLA.rl.mujoco.algorithms.a2c import A2C, A2CConfig
from Halo_VLA.rl.mujoco.config import NetworkConfig
from Halo_VLA.rl.mujoco.networks import GaussianPolicy, ValueNetwork
from Halo_VLA.rl.mujoco.rollout import RolloutBatch


def batch(advantage_sign: float) -> RolloutBatch:
    obs = torch.zeros(4, 1, 1)
    actions = torch.full((4, 1, 1), 0.5)
    return RolloutBatch(
        observations=obs,
        actions=actions,
        log_probs=torch.zeros(4, 1),
        rewards=torch.full((4, 1), advantage_sign),
        values=torch.zeros(4, 1),
        next_values=torch.zeros(4, 1),
        terminated=torch.zeros(4, 1, dtype=torch.bool),
        episode_ends=torch.ones(4, 1, dtype=torch.bool),
    )


def test_one_update_moves_the_mean_toward_good_actions_and_away_from_bad():
    network = NetworkConfig(policy_hidden=[4], value_hidden=[4], policy_output_gain=1.0)
    for sign in (1.0, -1.0):
        torch.manual_seed(0)
        policy, value = GaussianPolicy(1, 1, network), ValueNetwork(1, network)
        a2c = A2C(A2CConfig(type="a2c", optimizer="adam", policy_lr=0.05), policy, value, "cpu")
        before = float(policy.mean(torch.zeros(1, 1)))
        metrics = a2c.update(batch(sign))
        after = float(policy.mean(torch.zeros(1, 1)))
        assert (after - before) * sign > 0  # action 0.5 is above the mean
        assert metrics["value_loss"] > 0
