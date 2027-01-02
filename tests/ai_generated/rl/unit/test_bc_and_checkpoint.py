"""Behaviour cloning learns a simple mapping, and checkpoints round trip."""

import numpy as np
import pytest
import torch

from Navik_VLA.core.exceptions import CheckpointNotFoundError
from Navik_VLA.rl.bc.bc_trainer import BCTrainer
from Navik_VLA.rl.config.bc_config import BCConfig
from Navik_VLA.rl.policy.policy_checkpoint import PolicyCheckpoint
from Navik_VLA.simulation.bimanual.datagen.demo_dataset import DemoDataset


def test_bc_fits_and_checkpoint_round_trips(tmp_path):
    obs = np.random.default_rng(0).standard_normal((512, 4)).astype(np.float32)
    demos = DemoDataset(obs, 0.5 * obs[:, :2], np.array([512]))
    actor, critic = BCTrainer(BCConfig(epochs=40)).train(demos)
    dev = next(actor.parameters()).device
    x = torch.from_numpy(obs).to(dev)
    assert ((actor(x) - torch.from_numpy(demos.act).to(dev)) ** 2).mean() < 0.01

    PolicyCheckpoint.save(tmp_path / "bc.pt", actor, critic)
    loaded_actor, loaded_critic = PolicyCheckpoint.load(tmp_path / "bc.pt")
    x_cpu = torch.from_numpy(obs)
    torch.testing.assert_close(loaded_actor(x_cpu), actor(x).cpu())
    torch.testing.assert_close(loaded_critic(x_cpu), critic(x).cpu())


def test_missing_checkpoint(tmp_path):
    with pytest.raises(CheckpointNotFoundError):
        PolicyCheckpoint.load(tmp_path / "none.pt")
