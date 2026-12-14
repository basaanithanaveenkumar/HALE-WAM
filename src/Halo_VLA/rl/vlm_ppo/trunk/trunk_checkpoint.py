"""The file behaviour cloning writes and PPO starts from."""

from __future__ import annotations

from pathlib import Path

import torch

from Halo_VLA.exceptions import CheckpointNotFoundError
from Halo_VLA.rl.bimanual.policy.actor import Actor
from Halo_VLA.rl.vlm_ppo.trunk.hale_trunk import HaleTrunk


class TrunkCheckpoint:
    """Trunk weights and the cloned actor head."""

    @staticmethod
    def save(path: str | Path, trunk: HaleTrunk, actor: Actor) -> None:
        """Write both, creating the folder."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"trunk": trunk.state_dict(), "actor": actor.state_dict()}, path)

    @staticmethod
    def load(path: str | Path, trunk: HaleTrunk, actor: Actor) -> None:
        """Load into already-built modules.

        Raises:
            CheckpointNotFoundError: when there is no file at ``path``.
        """
        if not Path(path).is_file():
            raise CheckpointNotFoundError(f"no checkpoint at {path}; run the pretrain stage first")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        trunk.load_state_dict(saved["trunk"])
        actor.load_state_dict(saved["actor"])
