import torch

from Halo_VLA.rl.mujoco.rollout import discounted_returns, generalized_advantage


def gae(rewards, values, next_values, terminated, ends, gamma=0.9, lam=0.5):
    as_t = lambda x: torch.tensor(x, dtype=torch.float32)[:, None]  # noqa: E731
    return generalized_advantage(
        as_t(rewards),
        as_t(values),
        as_t(next_values),
        as_t(terminated).bool(),
        as_t(ends).bool(),
        gamma,
        lam,
    )


def test_gae_matches_the_recursion_by_hand():
    advantages, returns = gae([1, 2], [0.5, 1.0], [1.0, 3.0], [0, 0], [0, 0])
    delta1 = 2 + 0.9 * 3.0 - 1.0
    delta0 = 1 + 0.9 * 1.0 - 0.5
    torch.testing.assert_close(advantages[:, 0], torch.tensor([delta0 + 0.45 * delta1, delta1]))
    torch.testing.assert_close(returns, advantages + torch.tensor([[0.5], [1.0]]))


def test_termination_drops_the_next_value_and_the_chain():
    advantages, _ = gae([1, 2], [0.0, 0.0], [5.0, 5.0], [1, 0], [1, 0])
    torch.testing.assert_close(advantages[:, 0], torch.tensor([1.0, 2 + 0.9 * 5.0]))


def test_time_limit_still_bootstraps_but_stops_the_chain():
    advantages, _ = gae([1, 2], [0.0, 0.0], [5.0, 7.0], [0, 0], [1, 0])
    torch.testing.assert_close(advantages[:, 0], torch.tensor([1 + 0.9 * 5.0, 2 + 0.9 * 7.0]))


def test_lambda_one_without_values_is_the_discounted_return():
    rewards = [1.0, 0.0, 2.0]
    advantages, _ = gae(rewards, [0, 0, 0], [0, 0, 0], [0, 0, 1], [0, 0, 1], gamma=0.9, lam=1.0)
    expected = discounted_returns(torch.tensor(rewards), 0.9)
    torch.testing.assert_close(advantages[:, 0], expected)
    torch.testing.assert_close(expected, torch.tensor([1 + 0.81 * 2, 1.8, 2.0]))
