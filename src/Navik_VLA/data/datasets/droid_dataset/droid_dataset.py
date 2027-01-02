"""One item = one temporal window from one DROID episode."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch.utils.data import Dataset

from Navik_VLA.core.exceptions import DatasetNotFoundError, NavikVLAConfigError
from Navik_VLA.data.datasets.droid_dataset.droid_episode_index import DroidEpisodeIndexMixin
from Navik_VLA.data.datasets.droid_dataset.droid_episode_reader import DroidEpisodeReaderMixin
from Navik_VLA.data.datasets.droid_dataset.droid_prompt import DroidPromptMixin
from Navik_VLA.data.datasets.eo_dataset import build_image_transform

from .droid_config import DROIDConfig
from .frame_store import FrameStore
from .joint_scaler import JointScaler


class DROIDDataset(DroidPromptMixin, DroidEpisodeIndexMixin, DroidEpisodeReaderMixin, Dataset):
    """One item = one moment ``t`` of one DROID episode; every usable moment is an item.

    With a ``geometry_cache`` it also returns ``future_geometry`` and ``future_valid``.
    """

    def __init__(
        self,
        config: DROIDConfig | None = None,
        tokenizer=None,
        split: str = "train",
        geometry_cache=None,
        **kwargs,
    ):
        super().__init__()
        if config is None:
            config = DROIDConfig(**kwargs)
        self.cfg = config
        self.split = split
        self.root = Path(config.data_root).expanduser().resolve()
        if not self.root.is_dir():
            raise DatasetNotFoundError(f"data_root not found: {self.root}")

        self._setup_tokenizer(tokenizer)
        self.img_transform = build_image_transform(
            self.cfg.img_size, self.cfg.img_mean, self.cfg.img_std
        )

        self._load_meta()
        self.episodes = self._build_episode_list()
        if self.cfg.max_samples is not None:
            self.episodes = self.episodes[: self.cfg.max_samples]

        self.moments = [(number, t) for number, ep in enumerate(self.episodes) for t in self._anchors(ep)]
        self._frame_cache: dict[Path, list[torch.Tensor]] = {}
        self.geometry_cache = geometry_cache
        if geometry_cache is not None:
            for ep in self.episodes:
                for path in ep["video_paths"].values():
                    if path.is_file():
                        geometry_cache.ensure(path)

        self.frame_store = (
            FrameStore(config.frame_cache_dir, config.img_size, config.img_mean, config.img_std)
            if config.frame_cache_dir
            else None
        )
        self.action_scaler, self.state_scaler = self._fit_scalers() if config.normalize else (None, None)
        self.action_tokenizer = self._load_action_tokenizer() if config.action_tokens else None
        self._token_cache: dict[Path, np.ndarray] = {}

        logger.info(
            "DROIDDataset: {} episodes  camera={}  frames={}/+{}  stride={}",
            len(self.episodes),
            self.cfg.camera,
            self.cfg.num_sample_frames,
            self.cfg.num_predict_frames,
            self.cfg.frame_stride,
        )

    def _load_action_tokenizer(self):
        """Load dataset action-token bounds and verify bins/width match config."""
        from Navik_VLA.data.action_tokens.action_tokenizer import ActionTokenizer

        tokenizer = ActionTokenizer.load(self.root / "meta" / "action_tokens.json")
        if tokenizer.bins != self.cfg.action_token_bins or tokenizer.num_values != self.cfg.action_dim:
            raise NavikVLAConfigError(
                f"{self.root}/meta/action_tokens.json has {tokenizer.bins} bins x "
                f"{tokenizer.num_values} values; the model expects {self.cfg.action_token_bins} x "
                f"{self.cfg.action_dim}"
            )
        return tokenizer

    def _action_token_text(self, data_path: Path, t: int) -> str:
        """Render the next ``action_token_steps`` action tokens starting at ``t`` as text."""
        relative = data_path.relative_to(self.root / "data").with_suffix(".npy")
        path = self.root / "action_tokens" / relative
        if path not in self._token_cache:
            if not path.is_file():
                raise NavikVLAConfigError(f"no action tokens at {path}; run hale-wam-action-tokens")
            self._token_cache[path] = np.load(path)
        tokens = self._token_cache[path]
        rows = np.minimum(np.arange(t, t + self.cfg.action_token_steps), len(tokens) - 1)
        return self.action_vocab.text(tokens[rows])

    def _fit_scalers(self) -> tuple[JointScaler, JointScaler]:
        """Fit per-joint scalers across selected episodes and persist ``meta/joint_stats.json``."""
        loaded = [self._load_episode_parquet(ep["data_path"]) for ep in self.episodes]
        action = JointScaler.fit(np.concatenate([acts for acts, _, _ in loaded]))
        state = JointScaler.fit(np.concatenate([states for _, states, _ in loaded]))
        JointScaler.save(self.root / "meta" / "joint_stats.json", action, state)
        return action, state

    def __len__(self) -> int:
        return len(self.moments)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        number, t = self.moments[idx]
        ep = self.episodes[number]
        history, future = self._window(t, ep["length"])

        paths = list(ep["video_paths"].values())
        if all(path.is_file() for path in paths):
            images = torch.cat([self._frames(path, history) for path in paths])
            future_frames = torch.cat([self._frames(path, future) for path in paths])
        else:
            logger.warning("Video missing: {} - using dummy frames", [p for p in paths if not p.is_file()])
            images = self._dummy_frames(len(history) * len(paths))
            future_frames = self._dummy_frames(len(future) * len(paths))

        actions_all, states_all, _ = self._load_episode_parquet(ep["data_path"])
        raw_states = np.array(states_all, dtype=np.float32)
        if self.action_scaler is not None:
            actions_all = self.action_scaler.normalise(actions_all)
            states_all = self.state_scaler.normalise(states_all)
        actions, action_mask, states, state_mask = self._slice_actions_states(actions_all, states_all, t)

        user_body, asst_body = self._build_text(ep["task"] or "robot manipulation", num_images=images.size(0))
        input_ids, attention_mask_tok, labels = self._tokenise(user_body, asst_body)
        if self.action_tokenizer is not None:
            self._check_tokens_fit(input_ids)

        item = {
            "images": images,
            "future_frames": future_frames,
            "input_ids": input_ids,
            "attention_mask": attention_mask_tok,
            "labels": labels,
            "actions": actions,
            "action_mask": action_mask,
            "states": states,
            "state_mask": state_mask,
            "num_images": images.size(0),
            "pad_token_id": self.pad_token_id,
        }
        if self.geometry_cache is not None and all(path.is_file() for path in paths):
            labels = [self.geometry_cache.get(path, future) for path in paths]
            item["future_geometry"] = torch.cat([g for g, _ in labels])
            item["future_valid"] = torch.cat([v for _, v in labels])
            if self.cfg.consistency:
                item.update(self._consistency_fields(ep["episode_index"], paths, t, future, raw_states))
        return item

    def _consistency_fields(
        self,
        episode: int,
        paths: list[Path],
        t: int,
        future: list[int],
        raw_states: np.ndarray,
    ) -> dict[str, Any]:
        """Collect joint states, gravity offsets, and current depth for depth-action consistency."""
        from Navik_VLA.data.generation.geometry_encoding import decode_depth

        moments = [min(i, len(raw_states) - 1) for i in [t, *future]]
        depth_now = []
        for path in paths:
            geometry, valid = self.geometry_cache.get(path, [t])
            depth_now.append(torch.where(valid > 0.5, decode_depth(geometry[:, :1]), torch.zeros_like(valid))[0])
        kinematics = self.root / "kinematics" / f"episode_{episode:06d}.npz"
        if not kinematics.is_file():
            raise DatasetNotFoundError(f"no {kinematics}: replay the dataset with hale-wam-sim-replay")
        offsets = np.load(kinematics)["gravity_offset"]
        return {
            "joint_states": torch.from_numpy(raw_states[moments]),
            "joint_offsets": torch.from_numpy(offsets[moments[1:]].astype(np.float32)),
            "depth_now": torch.stack(depth_now),
        }

    def _check_tokens_fit(self, input_ids: torch.Tensor) -> None:
        """Ensure truncation does not drop any discrete action tokens."""
        vocab = self.action_vocab
        found = int(((input_ids >= vocab.first_id) & (input_ids < vocab.end_id)).sum())
        expected = self.cfg.action_token_steps * self.cfg.action_dim
        if found != expected:
            raise NavikVLAConfigError(
                f"only {found} of {expected} action tokens fit in max_seq_len={self.cfg.max_seq_len}; "
                "raise data.max_seq_len or lower model.action.token_steps"
            )

    def _slice_actions_states(
        self, acts: np.ndarray, sts: np.ndarray, t: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Slice the next ``action_horizon`` actions from ``t`` and the current state."""
        actions = torch.from_numpy(np.array(acts[t : t + self.cfg.action_horizon], dtype=np.float32))
        if actions.numel() == 0:
            actions = torch.zeros(0, self.cfg.action_dim)
        action_mask = torch.ones(actions.shape[0], dtype=torch.long)
        if t < sts.shape[0]:
            return (
                actions,
                action_mask,
                torch.from_numpy(np.array(sts[t : t + 1], dtype=np.float32)),
                torch.ones(1, dtype=torch.long),
            )
        return actions, action_mask, torch.zeros(1, self.cfg.state_dim), torch.zeros(1, dtype=torch.long)
