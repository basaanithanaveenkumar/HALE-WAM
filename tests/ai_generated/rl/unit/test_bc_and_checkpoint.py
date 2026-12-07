"""Behaviour cloning learns a simple mapping, and checkpoints round trip."""

import numpy as np
import pytest
import torch

from Halo_VLA.exceptions import CheckpointNotFoundError
from Halo_VLA.rl.bimanual.bc.bc_trainer import BCTrainer
from Halo_VLA.rl.bimanual.config.bc_config import BCConfig
from Halo_VLA.rl.bimanual.datagen.demo_dataset import DemoDataset
from Halo_VLA.rl.bimanual.policy.policy_checkpoint import PolicyCheckpoint


def test_bc_fits_and_checkpoint_round_trips(tmp_path):
    obs = np.random.default_rng(0).standard_normal((512, 4)).astype(np.float32)
    demos = DemoDataset(obs, 0.5 * obs[:, :2], np.array([512]))
    actor, critic = BCTrainer(BCConfig(epochs=40)).train(demos)
    x = torch.from_numpy(obs)
    assert ((actor(x) - torch.from_numpy(demos.act)) ** 2).mean() < 0.01

    PolicyCheckpoint.save(tmp_path / "bc.pt", actor, critic)
    loaded_actor, loaded_critic = PolicyCheckpoint.load(tmp_path / "bc.pt")
    torch.testing.assert_close(loaded_actor(x), actor(x))
    torch.testing.assert_close(loaded_critic(x), critic(x))


def test_missing_checkpoint(tmp_path):
    with pytest.raises(CheckpointNotFoundError):
        PolicyCheckpoint.load(tmp_path / "none.pt")
