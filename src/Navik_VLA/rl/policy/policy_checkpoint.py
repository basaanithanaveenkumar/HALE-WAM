"""Saving and loading the actor and critic together."""

from __future__ import annotations

from pathlib import Path

import torch

from Navik_VLA.core.exceptions import CheckpointNotFoundError
from Navik_VLA.rl.policy.actor import Actor
from Navik_VLA.rl.policy.critic import Critic


class PolicyCheckpoint:
    """The file that behaviour cloning writes and PPO starts from."""

    @staticmethod
    def save(path: str | Path, actor: Actor, critic: Critic) -> None:
        """Write both networks, creating the folder."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        obs_dim = int(actor.mu.numel()) if hasattr(actor, "mu") else int(actor.obs_dim)
        dims = [obs_dim, actor.log_std.numel()]
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "dims": dims}, path)

    @staticmethod
    def load(path: str | Path) -> tuple[Actor, Critic]:
        """Read both networks.

        Raises:
            CheckpointNotFoundError: when there is no file at ``path``.
        """
        if not Path(path).is_file():
            raise CheckpointNotFoundError(f"no checkpoint at {path}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        obs_dim, act_dim = saved["dims"]
        actor, critic = Actor(obs_dim, act_dim), Critic(obs_dim)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
        return actor, critic
