"""Checkpoints written before and after the package restructure load with the same call."""

from __future__ import annotations

import sys
import types

import pytest
import torch

from Halo_VLA.config import HaloVLMConfig
from Halo_VLA.exceptions import CheckpointNotFoundError
from Halo_VLA.utils.checkpoint_loader import CheckpointLoader


def _save_with_old_module_path(path, monkeypatch) -> None:
    """Pickle the config under ``config.model_config``, as the flat layout did."""
    old = types.ModuleType("config.model_config")
    old.HaloVLMConfig = HaloVLMConfig
    parent = types.ModuleType("config")
    parent.model_config = old
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "config", parent)
        patch.setitem(sys.modules, "config.model_config", old)
        patch.setattr(HaloVLMConfig, "__module__", "config.model_config")
        torch.save({"config": HaloVLMConfig(emb_dim=64)}, path)


@pytest.mark.parametrize("weights_only", [True, False])
def test_old_checkpoints_load(tmp_path, monkeypatch, weights_only: bool) -> None:
    path = tmp_path / "old.pt"
    _save_with_old_module_path(path, monkeypatch)
    config = CheckpointLoader.load(path, weights_only=weights_only)["config"]
    assert isinstance(config, HaloVLMConfig) and config.emb_dim == 64
    assert "config.model_config" not in sys.modules  # the alias does not outlive the load


def test_current_checkpoints_load(tmp_path) -> None:
    torch.save({"config": HaloVLMConfig(emb_dim=32)}, tmp_path / "new.pt")
    assert CheckpointLoader.load(tmp_path / "new.pt")["config"].emb_dim == 32


def test_missing_checkpoint_is_reported(tmp_path) -> None:
    with pytest.raises(CheckpointNotFoundError):
        CheckpointLoader.load(tmp_path / "absent.pt")
