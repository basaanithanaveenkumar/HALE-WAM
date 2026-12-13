from pathlib import Path

import pytest
from pydantic import ValidationError

from Halo_VLA.rl.mujoco.config import RLConfigReader

BASE = Path(__file__).parents[4] / "configs" / "rl_mujoco" / "base.yaml"


def test_base_config_loads_with_overrides_and_env_shortcut():
    config = RLConfigReader().read(BASE, ["train.total_steps=1234", "network.policy_hidden=[8]"])
    assert config.train.total_steps == 1234 and config.network.policy_hidden == [8]
    aloha = RLConfigReader().read(BASE, env="aloha/push_bar_with_grippers")
    assert (aloha.env.backend, aloha.env.id) == ("hale_sim", "aloha/push_bar_with_grippers")
    assert RLConfigReader().read(BASE, env="Ant-v5").env.backend == "gymnasium"


def test_unknown_keys_and_bad_values_are_rejected():
    with pytest.raises(ValidationError):
        RLConfigReader().read(BASE, ["train.totl_steps=5"])
    with pytest.raises(ValidationError):
        RLConfigReader().read(BASE, ["env.num_envs=0"])
