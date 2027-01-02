"""One training item = one **window** of frames from one episode + task text + state/action slice."""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch.utils.data import Dataset

from Navik_VLA.core.exceptions import DatasetNotFoundError
from Navik_VLA.data.datasets.airoa_moma_dataset.moma_episode_index import MomaEpisodeIndexMixin
from Navik_VLA.data.datasets.airoa_moma_dataset.moma_prompt import MomaPromptMixin
from Navik_VLA.data.datasets.eo_dataset import build_image_transform

from .airoa_moma_config import AiroaMomaConfig


class AiroaMomaDataset(MomaPromptMixin, MomaEpisodeIndexMixin, Dataset):
    """
    One training item = one **window** of frames from one episode + task text + state/action slice.

    ``images`` are ordered in time; the **last** image is the "future" target for the
    visual DiT head when ``num_sample_frames >= 2`` (matches ``compute_visual_prediction_loss``).
    """

    def __init__(
        self,
        config: AiroaMomaConfig | None = None,
        tokenizer=None,
        split: str = "train",
        **kwargs,
    ):
        super().__init__()
        if config is None:
            config = AiroaMomaConfig(**kwargs)
        self.cfg = config
        # 1. Check the data folder.
        self.split = split
        self._missing_states_reported = False
        self.root = Path(config.data_root).expanduser().resolve()
        if not self.root.is_dir():
            raise DatasetNotFoundError(f"data_root is not a directory: {self.root}")

        # 2. Tokenizer and image transform.
        self._setup_tokenizer(tokenizer)
        self.img_transform = build_image_transform(
            self.cfg.img_size, self.cfg.img_mean, self.cfg.img_std
        )

        # 3. Find the episodes (parquet metadata first, video files as a fallback) and filter them.
        raw = self._load_episodes()
        self.episodes = self._filter_episodes(raw)
        if self.cfg.max_samples is not None:
            self.episodes = self.episodes[: self.cfg.max_samples]

        logger.info(
            "AiroaMomaDataset: {} episodes under {} (camera={}, frames={}, stride={})",
            len(self.episodes),
            self.root,
            self.cfg.camera,
            self.cfg.num_sample_frames,
            self.cfg.frame_stride,
        )



    def _get_video_frame_count(self, video_path: Path) -> int:
        """
        Return frame count without decoding the video.

        Priority:
          1. stream.frames - set by most MP4 muxers, instant.
          2. Estimate from duration x fps - fast, off by ±1 at worst.
          3. Count demux packets (no decode) - much faster than full decode.
        Full-decode fallback is intentionally removed: it could take 30-40s on
        long robot episodes and was called on every __getitem__ call.
        """
        import av
        try:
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
        except Exception as e:
            logger.warning(f"Failed to get frame count for {video_path}: {e}")
            return 0
    def _read_frames_at_indices(self, video_path: Path, indices: Sequence[int]) -> list[torch.Tensor]:
        """Read specific frame indices using PyAV with a simple counter."""
        import av

        container = av.open(str(video_path))
        stream = container.streams.video[0]
        # 1. Decode frames in order and keep the requested ones.
        required = set(int(i) for i in indices)
        frame_map = {}
        frame_counter = 0

        for packet in container.demux(stream):
            for frame in packet.decode():
                if frame_counter in required:
                    img = frame.to_image().convert('RGB')
                    frame_map[frame_counter] = self.img_transform(img)
                    required.remove(frame_counter)
                    if not required:
                        break
                frame_counter += 1
            if not required:
                break

        container.close()

        # 2. Return them in the requested order, black where a frame was missing.
        blank = torch.zeros(3, self.cfg.img_size, self.cfg.img_size)
        out = []
        for i in indices:
            ii = int(i)
            if ii in frame_map:
                out.append(frame_map[ii])
            else:
                # This warning should now be rare because indices are clamped
                logger.warning(f"Frame index {ii} missing in {video_path.name}; using blank")
                out.append(blank.clone())
        return out
    def _load_state_trajectory(self, episode_index: int) -> np.ndarray | None:
        sub = self.root / self.cfg.state_npy_subdir / f"episode_{int(episode_index):06d}.npy"
        if not sub.is_file():
            return None
        arr = np.load(sub)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr.astype(np.float32)


    def _generate_dummy_frames(self, num_frames: int) -> torch.Tensor:
        """Return [num_frames, 3, H, W] black images."""
        shape = (num_frames, 3, self.cfg.img_size, self.cfg.img_size)
        return torch.zeros(shape, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        # 1. Which episode and video this item is.
        meta = self.episodes[idx]
        ep = int(meta.get("episode_index", idx))
        vid_path = self._video_path(ep, meta=meta)

        # 2. Its length: from metadata when available, otherwise by probing the video.
        T_meta = int(meta.get("length", 0) or 0)
        if T_meta > 0:
            T = T_meta
        elif vid_path.is_file():
            T = self._get_video_frame_count(vid_path)
        else:
            T = 0

        # 3. Pick a window of n input frames plus p future frames, spaced by the stride.
        # Short episodes get a smaller stride.
        n = self.cfg.num_sample_frames
        p = self.cfg.num_predict_frames  # future frames to predict
        total = n + p
        stride = self.cfg.frame_stride
        span = (total - 1) * stride + 1
        if T < span:
            stride = max(1, (T - 1) // max(total - 1, 1))
            span = (total - 1) * stride + 1
        t0_max = max(0, T - span)
        if self.split != "train" or t0_max == 0:
            t0 = 0
        else:
            # Seeded by the index, so an item always uses the same window.
            rng = random.Random(self.cfg.seed + idx)
            t0 = rng.randint(0, t0_max)
        all_indices = [t0 + j * stride for j in range(total)]
        frame_indices = all_indices[:n]   # context/input frames
        future_indices = all_indices[n:]  # prediction target frames

        # Keep every index inside the video.
        if vid_path.is_file() and T > 0:
            frame_indices = [min(i, T - 1) for i in frame_indices]
            future_indices = [min(i, T - 1) for i in future_indices]

        # 4. Read the frames.
        if not vid_path.is_file():
            logger.warning(f"Video missing: {vid_path} – using dummy frames")
            images = self._generate_dummy_frames(n)
            future_frames = self._generate_dummy_frames(p)
            frame_indices = list(range(n))
        else:
            frame_tensors = self._read_frames_at_indices(vid_path, frame_indices + future_indices)
            images = torch.stack(frame_tensors[:n], dim=0)           # [n, 3, H, W]
            future_frames = torch.stack(frame_tensors[n:], dim=0)    # [p, 3, H, W]

        # 5. Build the prompt and tokenise it.
        user_body, assistant_body = self._build_text(meta, num_images=n)
        input_ids, attention_mask, labels = self._tokenise_turns(user_body, assistant_body)

        # 6. States at the sampled frames, and actions derived from them.
        state_traj = self._load_state_trajectory(ep)
        actions, action_mask, states_per_frame, _ = self._align_actions_states(
            state_traj, frame_indices
        )
        # The prompt has one <state> token, so average the states into one vector.
        if states_per_frame.numel() > 0:
            states = states_per_frame.mean(dim=0, keepdim=True)
            state_mask = torch.ones(1, dtype=torch.long)
        else:
            states = torch.zeros(1, self.cfg.state_dim)
            state_mask = torch.zeros(1, dtype=torch.long)

        # 7. The training item.
        return {
            "images": images,
            "future_frames": future_frames,   # [p, 3, H, W] - prediction targets
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "actions": actions,
            "action_mask": action_mask,
            "states": states,
            "state_mask": state_mask,
            "num_images": images.size(0),
            "pad_token_id": self.pad_token_id,
        }

    def _warn_missing_states(self) -> None:
        """Say once per dataset (and per loader worker) that state files are missing."""
        if self._missing_states_reported:
            return
        self._missing_states_reported = True
        logger.warning(
            "no state file under {}: samples without one carry no action or state signal "
            "(the action loss is zero for them)",
            self.root / self.cfg.state_npy_subdir,
        )

    def _align_actions_states(
        self,
        state_traj: np.ndarray | None,
        frame_indices: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Align proprio to frame indices. Actions = consecutive differences in state.
        If no ``states/*.npy``, return empty tensors (masked).
        """
        n = len(frame_indices)
        D_a = self.cfg.action_dim
        D_s = self.cfg.state_dim
        # Without a state file there is nothing to learn from: return empty tensors, so the
        # action loss skips this sample instead of fitting made-up values.
        if state_traj is None:
            self._warn_missing_states()
            return (
                torch.zeros(0, D_a),
                torch.zeros(0, dtype=torch.long),
                torch.zeros(0, D_s),
                torch.zeros(0, dtype=torch.long),
            )

        # 1. Take the state rows at the sampled frames.
        T = state_traj.shape[0]
        idx = [min(max(0, i), T - 1) for i in frame_indices]
        sel = state_traj[idx]  # [n, d_raw]
        d_raw = sel.shape[1]

        # 2. States, padded or cut to state_dim.
        states = np.zeros((sel.shape[0], D_s), dtype=np.float32)
        d_use = min(d_raw, D_s)
        states[:, :d_use] = sel[:, :d_use]
        state_mask = torch.ones(states.shape[0], dtype=torch.long)

        # 3. Actions are the differences between consecutive states.
        diff = np.diff(sel, axis=0)  # [n-1, d_raw]
        if diff.size == 0:
            return (
                torch.zeros(0, D_a),
                torch.zeros(0, dtype=torch.long),
                torch.from_numpy(states),
                state_mask,
            )
        actions = np.zeros((diff.shape[0], D_a), dtype=np.float32)
        d_act = min(d_raw, D_a)
        actions[:, :d_act] = diff[:, :d_act]
        action_mask = torch.ones(actions.shape[0], dtype=torch.long)

        # 4. Cut to max_action_len.
        max_t = self.cfg.max_action_len
        if actions.shape[0] > max_t:
            actions = actions[:max_t]
            action_mask = action_mask[:max_t]

        return (
            torch.from_numpy(actions),
            action_mask,
            torch.from_numpy(states),
            state_mask,
        )
