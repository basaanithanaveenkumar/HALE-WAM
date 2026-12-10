import torch

from Halo_VLA.rl.mujoco.algorithms.ppo.ppo import clipped_surrogate


def test_clipping_removes_the_gain_beyond_the_trust_region():
    old = torch.zeros(4)
    new = torch.log(torch.tensor([1.5, 0.5, 1.1, 0.9]))
    advantages = torch.tensor([1.0, -1.0, 1.0, -1.0])
    loss, fraction = clipped_surrogate(new, old, advantages, clip=0.2)
    # ratios 1.5 and 0.5 are cut to 1.2 and 0.8; 1.1 and 0.9 are inside the region
    expected = -torch.tensor([1.2 * 1, 0.8 * -1, 1.1 * 1, 0.9 * -1]).mean()
    torch.testing.assert_close(loss, expected)
    assert fraction == 0.5


def test_clipping_never_hides_a_loss():
    # a worse action whose probability went up keeps its full (unclipped) penalty
    loss, _ = clipped_surrogate(
        torch.log(torch.tensor([2.0])), torch.zeros(1), torch.tensor([-1.0]), 0.2
    )
    torch.testing.assert_close(loss, torch.tensor(2.0))
