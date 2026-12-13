"""Read a run config: YAML inheritance, then command-line overrides, then validation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from hale_core.config.dict_merger import DictMerger
from hale_core.config.load import load_yaml_tree, validate_config
from hale_core.config.override_parser import OverrideParser

from Halo_VLA.rl.mujoco.config.rl_config import RLConfig


class RLConfigReader:
    """``read("configs/rl_mujoco/ppo.yaml", ["algorithm.clip_range=0.1"], env="Ant-v5")``."""

    def read(
        self, path: str | Path, overrides: Sequence[str] = (), env: str | None = None
    ) -> RLConfig:
        """The validated config.

        Args:
            path: YAML file; ``inherits:`` chains are merged first.
            overrides: ``key.path=value`` strings, values parsed as YAML.
            env: shortcut for the task: ``aloha/<task>`` and ``g1/<task>`` select the
                ``hale_sim`` backend, anything else a Gymnasium id.
        """
        raw = load_yaml_tree(path)
        settings = list(overrides)
        if env is not None:
            backend = "hale_sim" if "/" in env else "gymnasium"
            settings = [f"env.backend={backend}", f"env.id={env}", *settings]
        if settings:
            raw = DictMerger().merge(raw, OverrideParser().parse(settings, raw))
        return validate_config(raw, RLConfig)
