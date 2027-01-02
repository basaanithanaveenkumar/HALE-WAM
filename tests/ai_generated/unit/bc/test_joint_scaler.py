import numpy as np
import pytest

from Navik_VLA.data.datasets.droid_dataset.joint_scaler import JointScaler


def test_round_trip_and_constant_joint(tmp_path):
    values = np.array([[0.0, 5.0, 0.002], [2.0, 5.0, 0.037]], np.float32)
    scaler = JointScaler.fit(values)
    scaled = scaler.normalise(values)
    np.testing.assert_allclose(scaled[:, 0], [-1, 1])
    np.testing.assert_allclose(scaled[:, 1], [0, 0])  # a joint that never moves
    np.testing.assert_allclose(
        scaled[:, 2], [-1, 1], rtol=1e-5
    )  # a gripper counts as much as an arm
    np.testing.assert_allclose(scaler.denormalise(scaled), values, rtol=1e-6)

    JointScaler.save(tmp_path / "s.json", scaler, scaler)
    action, _ = JointScaler.load(tmp_path / "s.json")
    np.testing.assert_allclose(action.mean, scaler.mean)


def test_empty_input_raises():
    with pytest.raises(ValueError):
        JointScaler.fit(np.zeros((0, 3)))
