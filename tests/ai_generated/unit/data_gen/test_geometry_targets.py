"""Channel layout of the world model's targets."""

import pytest
import torch

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.nn.models.visual_prediction.world_model_targets import WorldModelTargets


def test_layout_follows_a_fixed_order_whatever_the_order_given():
    targets = WorldModelTargets(["normal", "rgb", "depth"])
    assert targets.names == ("rgb", "depth", "normal") and targets.channels == 7
    assert (
        targets.slice("rgb") == slice(0, 3)
        and targets.slice("depth") == slice(3, 4)
        and targets.slice("normal") == slice(4, 7)
    )
    geometry = WorldModelTargets(["depth", "normal"])
    assert geometry.rgb_channels == 0 and geometry.slice("depth") == slice(0, 1)
    assert geometry.label_channels() == [0, 1, 2, 3]
    assert WorldModelTargets(["normal"]).label_channels() == [1, 2, 3]


def test_flow_weights_down_weight_rgb_only_next_to_geometry():
    assert WorldModelTargets(["depth", "normal"]).flow_weights(0.25) is None
    weights = WorldModelTargets(["rgb", "depth", "normal"]).flow_weights(0.25)
    assert torch.isclose(weights.mean(), torch.tensor(1.0)) and weights[0] < weights[3]


@pytest.mark.parametrize("bad", [[], ["depth", "depth"], ["thermal"]])
def test_invalid_targets(bad):
    with pytest.raises(NavikVLAConfigError):
        WorldModelTargets(bad)
