"""Demo file round trip and return targets."""

import numpy as np
import pytest

from Navik_VLA.core.exceptions import DatasetNotFoundError
from Navik_VLA.simulation.bimanual.datagen.demo_dataset import DemoDataset


def test_returns_discount_towards_each_episode_end():
    demos = DemoDataset(np.zeros((3, 2)), np.zeros((3, 1)), np.array([2, 1]))
    np.testing.assert_allclose(demos.returns(0.5), [0.5, 1.0, 1.0])


def test_save_and_load(tmp_path):
    demos = DemoDataset(np.ones((3, 2), np.float32), np.zeros((3, 1), np.float32), np.array([3]))
    demos.save(tmp_path / "sub" / "demos.npz")
    np.testing.assert_array_equal(DemoDataset.load(tmp_path / "sub" / "demos.npz").obs, demos.obs)


def test_missing_file(tmp_path):
    with pytest.raises(DatasetNotFoundError):
        DemoDataset.load(tmp_path / "none.npz")
