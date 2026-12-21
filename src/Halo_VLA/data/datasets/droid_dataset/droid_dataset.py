"""One item = one temporal window from one DROID episode."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch.utils.data import Dataset

from Halo_VLA.core.exceptions import DatasetNotFoundError, HaloVLAConfigError
from Halo_VLA.data.datasets.droid_dataset.droid_episode_index import DroidEpisodeIndexMixin
from Halo_VLA.data.datasets.droid_dataset.droid_prompt import DroidPromptMixin
from Halo_VLA.data.datasets.eo_dataset import build_image_transform

from .droid_config import DROIDConfig
from .frame_store import FrameStore
from .joint_scaler import JointScaler


# Dataset
class DROIDDataset(DroidPromptMixin, DroidEpisodeIndexMixin, Dataset):
    """
    One item = one moment ``t`` of one DROID episode; every usable moment is an item.

    ``images``        [n, 3, H, W]  - the frames up to ``t``, ``frame_stride`` apart
    ``future_frames`` [p, 3, H, W]  - the ``num_predict_frames`` frames after ``t``
    ``actions``       [A, action_dim] - the next ``action_horizon`` actions from ``t``
    ``states``        [1, state_dim] - the robot state at ``t``

    With a ``geometry_cache`` (a :class:`~Halo_VLA.data.generation.GeometryCache`) it also returns the
    teacher's labels of the future frames: ``future_geometry`` [p, 4, H, W] and ``future_valid`` [p, 1, H, W].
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
        # 1. Check the data folder.
        self.root = Path(config.data_root).expanduser().resolve()
        if not self.root.is_dir():
            raise DatasetNotFoundError(f"data_root not found: {self.root}")

        # 2. Tokenizer and image transform.
        self._setup_tokenizer(tokenizer)
        self.img_transform = build_image_transform(
            self.cfg.img_size, self.cfg.img_mean, self.cfg.img_std
        )

        # 3. Read the dataset metadata and list the episodes.
        self._load_meta()
        self.episodes = self._build_episode_list()

        if self.cfg.max_samples is not None:
            self.episodes = self.episodes[: self.cfg.max_samples]
        # 4. Every moment with a full history and future is one item.
        self.moments = [(number, t) for number, ep in enumerate(self.episodes) for t in self._anchors(ep)]
        self._frame_cache: dict[Path, list[torch.Tensor]] = {}
        # Depth and normal labels are generated here, before training starts, for every video not yet labelled.
        self.geometry_cache = geometry_cache
        if geometry_cache is not None:
            for ep in self.episodes:
                for path in ep["video_paths"].values():
                    if path.is_file():
                        geometry_cache.ensure(path)
        # 5. Optional: frames cached on disk, and per-joint scaling of actions and states.
        self.frame_store = None
        if config.frame_cache_dir:
            self.frame_store = FrameStore(config.frame_cache_dir, config.img_size, config.img_mean, config.img_std)
        self.action_scaler, self.state_scaler = self._fit_scalers() if config.normalize else (None, None)
        # 6. Optional: ground-truth action tokens written by hale-wam-action-tokens.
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

    # Metadata loading

    def _load_action_tokenizer(self):
        """The dataset's token bounds; their bins and size must match the model's."""
        from Halo_VLA.data.action_tokens.action_tokenizer import ActionTokenizer

        tokenizer = ActionTokenizer.load(self.root / "meta" / "action_tokens.json")
        if tokenizer.bins != self.cfg.action_token_bins or tokenizer.num_values != self.cfg.action_dim:
            raise HaloVLAConfigError(
                f"{self.root}/meta/action_tokens.json has {tokenizer.bins} bins x "
                f"{tokenizer.num_values} values; the model expects {self.cfg.action_token_bins} x "
                f"{self.cfg.action_dim}"
            )
        return tokenizer

    def _action_token_text(self, data_path: Path, t: int) -> str:
        """Tokens of the ``action_token_steps`` actions from ``t`` (the last one repeated past the
        end of the episode), as text."""
        relative = data_path.relative_to(self.root / "data").with_suffix(".npy")
        path = self.root / "action_tokens" / relative
        if path not in self._token_cache:
            if not path.is_file():
                raise HaloVLAConfigError(f"no action tokens at {path}; run hale-wam-action-tokens")
            self._token_cache[path] = np.load(path)
        tokens = self._token_cache[path]
        rows = np.minimum(np.arange(t, t + self.cfg.action_token_steps), len(tokens) - 1)
        return self.action_vocab.text(tokens[rows])

    def _fit_scalers(self) -> tuple[JointScaler, JointScaler]:
        """Statistics over all chosen episodes, also written to ``meta/joint_stats.json``."""
        loaded = [self._load_episode_parquet(ep["data_path"]) for ep in self.episodes]
        action = JointScaler.fit(np.concatenate([acts for acts, _, _ in loaded]))
        state = JointScaler.fit(np.concatenate([states for _, states, _ in loaded]))
        JointScaler.save(self.root / "meta" / "joint_stats.json", action, state)
        return action, state


    # Episode list construction


    # Tokenizer


    # Episode data loading

    def _load_episode_parquet(
        self, data_path: Path
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """
        Parse a per-episode parquet file.

        Returns:
            actions  : float32 [T, action_dim]
            states   : float32 [T, state_dim]
            length   : int  (number of frames / rows)
        """
        try:
            import pyarrow.parquet as pq
        except ImportError:
            logger.warning("pyarrow not available; returning dummy actions/states.")
            return (
                np.zeros((0, self.cfg.action_dim), np.float32),
                np.zeros((0, self.cfg.state_dim), np.float32),
                0,
            )

        # A missing or unreadable file gives empty arrays; the sample then has no actions.
        if not data_path.is_file():
            return (
                np.zeros((0, self.cfg.action_dim), np.float32),
                np.zeros((0, self.cfg.state_dim), np.float32),
                0,
            )

        try:
            table = pq.read_table(data_path)
        except Exception as exc:
            logger.warning("Could not read {}: {}", data_path, exc)
            return (
                np.zeros((0, self.cfg.action_dim), np.float32),
                np.zeros((0, self.cfg.state_dim), np.float32),
                0,
            )

        # 1. One row per timestep.
        T = table.num_rows
        names = set(table.schema.names)

        # Actions
        # 2. Actions, padded or cut to action_dim.
        action_col = next(
            (c for c in ("action", "action.cartesian_velocity", "actions") if c in names),
            None,
        )
        if action_col:
            raw_act = table[action_col].to_pylist()
            acts = self._nested_to_array(raw_act, T)
        else:
            acts = np.zeros((T, 0), np.float32)

        D_a = self.cfg.action_dim
        if acts.shape[1] >= D_a:
            acts = acts[:, :D_a]
        else:
            pad = np.zeros((T, D_a - acts.shape[1]), np.float32)
            acts = np.concatenate([acts, pad], axis=1)

        # States
        # 3. States, padded or cut to state_dim.
        state_col = next(
            (c for c in ("observation.state", "state", "observation.robot_state")
             if c in names),
            None,
        )
        if state_col:
            raw_st = table[state_col].to_pylist()
            sts = self._nested_to_array(raw_st, T)
        else:
            sts = np.zeros((T, 0), np.float32)

        D_s = self.cfg.state_dim
        if sts.shape[1] >= D_s:
            sts = sts[:, :D_s]
        else:
            pad = np.zeros((T, D_s - sts.shape[1]), np.float32)
            sts = np.concatenate([sts, pad], axis=1)

        return acts.astype(np.float32), sts.astype(np.float32), T

    @staticmethod
    def _nested_to_array(rows: list[Any], T: int) -> np.ndarray:
        """
        Convert a list of rows (each a float or list[float]) to float32 [T, D].
        Handles both scalar and vector action/state formats.
        """
        if not rows:
            return np.zeros((T, 1), np.float32)
        first = rows[0]
        if isinstance(first, (int, float)):
            return np.array(rows, dtype=np.float32).reshape(T, 1)
        try:
            arr = np.array(rows, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(T, 1)
            return arr
        except (ValueError, TypeError):
            # Ragged rows - pad each to max width
            maxd = max((len(r) if isinstance(r, (list, tuple)) else 1) for r in rows)
            out = np.zeros((T, maxd), np.float32)
            for i, r in enumerate(rows):
                if isinstance(r, (list, tuple)):
                    d = min(len(r), maxd)
                    out[i, :d] = r[:d]
                else:
                    out[i, 0] = float(r)
            return out

    # Video frame reading (PyAV, same approach as AiroaMomaDataset)

    def _get_video_length(self, video_path: Path) -> int:
        """Return frame count without full decode."""
        try:
            import av
            # Read everything inside the block: the stream cannot be used once the file is closed.
            with av.open(str(video_path)) as container:
                stream = container.streams.video[0]
                # Cheapest first: the frame count stored in the stream header.
                if stream.frames and stream.frames > 0:
                    return int(stream.frames)
                # Otherwise estimate it from duration and frame rate.
                if stream.duration and stream.average_rate:
                    seconds = float(stream.duration * stream.time_base)
                    rate = float(stream.average_rate)
                    if seconds > 0 and rate > 0:
                        return max(1, round(seconds * rate))
                # Otherwise count the packets without decoding pixels.
                return max(sum(1 for packet in container.demux(stream) if packet.size > 0), 1)
        except Exception as exc:
            logger.warning("Could not get length of {}: {}", video_path, exc)
            return 0

    def _read_frames_at_indices(
        self, video_path: Path, indices: Sequence[int]
    ) -> list[torch.Tensor]:
        """Decode specific frame indices using PyAV with a sequential counter."""
        try:
            import av
        except ImportError as exc:
            from hale_core.exceptions import MissingDependencyError

            raise MissingDependencyError("av", "PyAV decodes DROID videos: pip install av") from exc

        blank = torch.zeros(3, self.cfg.img_size, self.cfg.img_size)
        if not video_path.is_file():
            return [blank.clone() for _ in indices]

        # 1. A video that cannot be opened gives black frames.
        try:
            container = av.open(str(video_path))
        except Exception as exc:
            logger.warning("Cannot open {}: {}", video_path, exc)
            return [blank.clone() for _ in indices]

        stream = container.streams.video[0]
        required = set(int(i) for i in indices)
        frame_map: dict[int, torch.Tensor] = {}
        counter = 0

        # 2. Decode in order and keep only the requested frames.
        for packet in container.demux(stream):
            for frame in packet.decode():
                if counter in required:
                    img = frame.to_image().convert("RGB")
                    frame_map[counter] = self.img_transform(img)
                    required.discard(counter)
                    if not required:
                        break
                counter += 1
            if not required:
                break

        container.close()

        # 3. Return them in the requested order, black where missing.
        return [frame_map.get(int(i), blank.clone()) for i in indices]

    def _dummy_frames(self, n: int) -> torch.Tensor:
        return torch.zeros(n, 3, self.cfg.img_size, self.cfg.img_size)

    # Conversation / tokenisation


    # Moments and windows

    def _episode_length(self, episode: dict[str, Any]) -> int:
        """Frames in an episode: metadata, then parquet row count, then the video itself."""
        length = int(episode["length"] or 0)
        if length == 0 and episode["data_path"].is_file():
            try:
                import pyarrow.parquet as pq

                length = pq.read_metadata(episode["data_path"]).num_rows
            except (ImportError, OSError, ValueError) as exc:
                # pyarrow missing or unreadable parquet: fall back to the video length below
                logger.debug("cannot read row count of {}: {}", episode["data_path"], exc)
        if length == 0 and episode["video_path"].is_file():
            length = self._get_video_length(episode["video_path"])
        episode["length"] = length
        return length

    def _anchors(self, episode: dict[str, Any]) -> list[int]:
        """The moments ``t`` of an episode whose history and future both fit inside it."""
        length = self._episode_length(episode)
        if self.cfg.all_moments:  # a robot starting an episode has no history yet: train on that too
            return list(range(max(length, 1)))
        first = (self.cfg.num_sample_frames - 1) * self.cfg.frame_stride
        last = length - 1 - self.cfg.num_predict_frames * self.cfg.frame_stride
        # An episode too short for a full window still gives one, with its ends repeated.
        return list(range(first, last + 1)) if last >= first else [max(0, min(first, length - 1))]

    def _window(self, t: int, length: int) -> tuple[list[int], list[int]]:
        """``(history indices ending at t, future indices)``, clamped to the episode."""
        n, p, stride = self.cfg.num_sample_frames, self.cfg.num_predict_frames, self.cfg.frame_stride
        clamp = lambda i: max(0, min(i, max(length - 1, 0)))  # noqa: E731
        return [clamp(t - (n - 1 - j) * stride) for j in range(n)], [clamp(t + (j + 1) * stride) for j in range(p)]

    def _frames(self, video_path: Path, indices: Sequence[int]) -> torch.Tensor:
        """Frames of one episode; the video is decoded once and kept, since every item needs it."""
        if self.frame_store is not None:
            return self.frame_store.get(video_path, indices)
        if video_path not in self._frame_cache:
            length = self._get_video_length(video_path)
            if length == 0:  # never train on black frames in place of a video that is there
                raise DatasetNotFoundError(f"cannot read any frame of {video_path}")
            self._frame_cache[video_path] = self._read_frames_at_indices(video_path, range(length))
        frames = self._frame_cache[video_path]
        return torch.stack([frames[min(i, len(frames) - 1)] for i in indices])

    # __len__ / __getitem__

    def __len__(self) -> int:
        return len(self.moments)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        # 1. The episode and the moment inside it.
        number, t = self.moments[idx]
        ep = self.episodes[number]
        history, future = self._window(t, ep["length"])

        # 2. Frames of every camera, stacked camera-major.
        paths = list(ep["video_paths"].values())
        if all(path.is_file() for path in paths):
            images = torch.cat([self._frames(path, history) for path in paths])
            future_frames = torch.cat([self._frames(path, future) for path in paths])
        else:
            logger.warning("Video missing: {} - using dummy frames", [p for p in paths if not p.is_file()])
            images = self._dummy_frames(len(history) * len(paths))
            future_frames = self._dummy_frames(len(future) * len(paths))

        # 3. The state now, and the actions that come next.
        actions_all, states_all, _ = self._load_episode_parquet(ep["data_path"])
        raw_states = np.array(states_all, dtype=np.float32)  # joint positions as recorded, for the consistency loss
        if self.action_scaler is not None:
            actions_all = self.action_scaler.normalise(actions_all)
            states_all = self.state_scaler.normalise(states_all)
        actions, action_mask, states, state_mask = self._slice_actions_states(actions_all, states_all, t)

        # 4. Conversation tokens.
        user_body, asst_body = self._build_text(ep["task"] or "robot manipulation", num_images=images.size(0))
        input_ids, attention_mask_tok, labels = self._tokenise(user_body, asst_body)
        if self.action_tokenizer is not None:
            self._check_tokens_fit(input_ids)

        item = {
            "images": images,                      # [n, 3, H, W]
            "future_frames": future_frames,        # [p, 3, H, W]
            "input_ids": input_ids,                # [seq_len]
            "attention_mask": attention_mask_tok,  # [seq_len]
            "labels": labels,                      # [seq_len]
            "actions": actions,                    # [A, action_dim]
            "action_mask": action_mask,            # [A]
            "states": states,                      # [1, state_dim]
            "state_mask": state_mask,              # [1]
            "num_images": images.size(0),
            "pad_token_id": self.pad_token_id,
        }
        # 5. The teacher's depth and normal labels of the same future frames, every camera.
        if self.geometry_cache is not None and all(path.is_file() for path in paths):
            labels = [self.geometry_cache.get(path, future) for path in paths]
            item["future_geometry"] = torch.cat([g for g, _ in labels])  # [C * p, 4, H, W]
            item["future_valid"] = torch.cat([v for _, v in labels])  # [C * p, 1, H, W]
            if self.cfg.consistency:
                item.update(self._consistency_fields(ep["episode_index"], paths, t, future, raw_states))
        return item

    def _consistency_fields(self, episode: int, paths: list[Path], t: int, future: list[int],
                            raw_states: np.ndarray) -> dict[str, Any]:
        """What the depth-action consistency loss needs besides the labels of the future frames:
        the joint positions now and at each predicted moment, the gravity compensation the
        generator added to the commanded targets there (``hale-wam-sim-replay`` stores it), and
        the observed depth now."""
        from Halo_VLA.data.generation.geometry_encoding import decode_depth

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
            "joint_offsets": torch.from_numpy(offsets[moments[1:]].astype(np.float32)),  # at each predicted moment
            "depth_now": torch.stack(depth_now),
        }

    def _check_tokens_fit(self, input_ids: torch.Tensor) -> None:
        """Truncation must not cut the action tokens: that would silently train on half a chunk."""
        vocab = self.action_vocab
        found = int(((input_ids >= vocab.first_id) & (input_ids < vocab.end_id)).sum())
        expected = self.cfg.action_token_steps * self.cfg.action_dim
        if found != expected:
            raise HaloVLAConfigError(
                f"only {found} of {expected} action tokens fit in max_seq_len={self.cfg.max_seq_len}; "
                "raise data.max_seq_len or lower model.action.token_steps"
            )

    def _slice_actions_states(
        self, acts: np.ndarray, sts: np.ndarray, t: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The next ``action_horizon`` actions from ``t`` (as recorded) and the state at ``t``.

        Steps past the end of the episode are masked. Without a data file everything is empty or
        zero and only the vision and language branches train.
        """
        actions = torch.from_numpy(np.array(acts[t : t + self.cfg.action_horizon], dtype=np.float32))
        if actions.numel() == 0:
            actions = torch.zeros(0, self.cfg.action_dim)
        action_mask = torch.ones(actions.shape[0], dtype=torch.long)
        if t < sts.shape[0]:
            return actions, action_mask, torch.from_numpy(np.array(sts[t : t + 1], dtype=np.float32)), torch.ones(1, dtype=torch.long)
        return actions, action_mask, torch.zeros(1, self.cfg.state_dim), torch.zeros(1, dtype=torch.long)
