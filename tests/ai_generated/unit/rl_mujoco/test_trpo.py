import torch
from torch.distributions import kl_divergence

from Halo_VLA.rl.mujoco.algorithms.trpo import TRPO, TRPOConfig, conjugate_gradient
from Halo_VLA.rl.mujoco.config import NetworkConfig
from Halo_VLA.rl.mujoco.networks import GaussianPolicy, ValueNetwork
from Halo_VLA.rl.mujoco.rollout import RolloutBatch


def test_conjugate_gradient_solves_a_positive_definite_system():
    torch.manual_seed(0)
    m = torch.randn(6, 6, dtype=torch.float64)
    a = m @ m.T + 6 * torch.eye(6, dtype=torch.float64)
    b = torch.randn(6, dtype=torch.float64)
    x = conjugate_gradient(lambda v: a @ v, b, iterations=6)
    torch.testing.assert_close(a @ x, b)


def test_update_stays_inside_the_trust_region_and_improves_the_surrogate():
    torch.manual_seed(0)
    network = NetworkConfig(policy_hidden=[8], value_hidden=[8], policy_output_gain=1.0)
    policy, value = GaussianPolicy(2, 1, network), ValueNetwork(2, network)
    obs = torch.randn(64, 1, 2)
    with torch.no_grad():
        actions, log_probs = policy.act(obs.flatten(0, 1))
    rewards = actions.view(64, 1)  # larger actions are better
    batch = RolloutBatch(
        observations=obs,
        actions=actions.view(64, 1, 1),
        log_probs=log_probs.view(64, 1),
        rewards=rewards,
        values=torch.zeros(64, 1),
        next_values=torch.zeros(64, 1),
        terminated=torch.ones(64, 1, dtype=torch.bool),
        episode_ends=torch.ones(64, 1, dtype=torch.bool),
    )
    with torch.no_grad():
        before = policy.distribution(obs.flatten(0, 1))
        before_mean = before.mean.clone()
    trpo = TRPO(TRPOConfig(type="trpo", max_kl=0.01), policy, value, "cpu")
    metrics = trpo.update(batch)
    with torch.no_grad():
        kl = kl_divergence(before, policy.distribution(obs.flatten(0, 1))).mean()
        moved = (policy.mean(obs.flatten(0, 1)) - before_mean).mean()
    assert metrics["step_accepted"] == 1.0 and metrics["improvement"] > 0
    assert 0 < float(kl) <= 0.01 + 1e-6 and moved > 0
