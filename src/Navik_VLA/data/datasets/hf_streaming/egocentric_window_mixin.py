"""Window assembly, session precalibration iteration, and episode sampling mixin."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
from loguru import logger

from Navik_VLA.core.exceptions import DatasetNotFoundError
from Navik_VLA.data.datasets.embodiment_slots import EmbodimentSlots
from Navik_VLA.data.datasets.hf_streaming.egocentric_metadata_mixin import gated_repo_message
from Navik_VLA.data.datasets.horizon_sampler import HorizonWindowSampler


class EgocentricWindowMixin:
    """Episode window building, clip window fallback, and episode inspection helpers.

    Mixed into :class:`StreamingEgocentricDataset`; relies on attributes set in ``__init__``.
    """

    def iter_session_frames(self) -> Iterator[tuple[tuple[str, float, float], torch.Tensor]]:
        """Yield ``(session_key, frames [N, 3, H, W])`` once per unique LeRobot v3 session."""
        from huggingface_hub import HfApi

        try:
            repo_files = HfApi().list_repo_files(self.repo_id, repo_type="dataset")
        except Exception as exc:
            logger.warning("cannot inspect {} for GeoCalib precalibration: {}", self.repo_id, exc)
            return
        if not any(f.startswith("meta/episodes/") and f.endswith(".parquet") for f in repo_files):
            return

        try:
            _, task_lookup, episodes = self._load_lerobot_v3_metadata(repo_files)
        except DatasetNotFoundError:
            logger.error("{}", gated_repo_message(self.repo_id))
            raise
        seen: set[tuple[str, float, float]] = set()
        n, stride = self.cfg.num_sample_frames, max(1, self.cfg.frame_stride)
        limit = self.cfg.max_samples

        for ep in episodes:
            if limit is not None and len(seen) >= limit:
                return
            if self._episode_instruction(ep, [], task_lookup) is None:
                continue
            video_prefix = self._find_video_prefix(ep)
            if video_prefix is None:
                continue
            vid_chunk = int(ep.get(f"{video_prefix}/chunk_index", 0))
            vid_file = int(ep.get(f"{video_prefix}/file_index", 0))
            vid_rel = f"{video_prefix}/chunk-{vid_chunk:03d}/file-{vid_file:03d}.mp4"
            from_ts = float(ep.get(f"{video_prefix}/from_timestamp", 0.0))
            to_ts = float(ep.get(f"{video_prefix}/to_timestamp", 1e9))
            session_key = (vid_rel, from_ts, to_ts)
            if session_key in seen:
                continue
            ep_len = int(ep.get("length", 64))
            sampler = self._sampler()
            decode_len = min(ep_len, max(self._history_indices(0, ep_len)) + 1) if sampler is not None else ep_len
            try:
                frames = self._decode_mp4_segment(vid_rel, from_ts, to_ts, expected_len=decode_len)
            except Exception as exc:
                logger.warning("skipping unreadable egocentric video {} during precalibration: {}", vid_rel, exc)
                continue
            if not frames:
                continue
            length = len(frames)
            t = 0 if sampler is not None else max(0, min((n - 1) * stride, length - 1))
            hist_idx = self._history_indices(t, length)
            seen.add(session_key)
            yield session_key, torch.stack([frames[i] for i in hist_idx])

    def _log_horizon_timing(self, sampler: HorizonWindowSampler, n: int, p: int, multi_state: bool) -> None:
        if getattr(self, "_timing_logged", False):
            return
        fps = sampler.fps
        pred_s = sampler.prediction_horizon_seconds
        hist_s = float(sampler.history_horizon_seconds) if sampler.has_history_horizon else 0.0
        stride_s = (
            float(sampler.stride_horizon_seconds)
            if sampler.stride_horizon_seconds and sampler.stride_horizon_seconds > 0
            else pred_s
        )
        act_dt = pred_s / max(1, self.cfg.action_horizon)
        fut_s = [
            f"{HorizonWindowSampler.round_half_up((j + 1) * sampler.pred_frame_step) / fps:.2f}"
            for j in range(p)
        ]
        logger.info(
            "egocentric horizons @ {} fps: prediction={:.2f}s ({} actions every {:.3f}s, "
            "{} future frames at +[{}]s), history={:.2f}s ({} frames/{} states), stride={:.2f}s ({} frames)",
            fps, pred_s, self.cfg.action_horizon, act_dt, p, ", ".join(fut_s),
            hist_s, n, n if multi_state else 1, stride_s, sampler.stride_frames,
        )
        self._timing_logged = True

    def _action_episode_windows(
        self,
        frames: list[torch.Tensor],
        ep_rows: list[dict[str, Any]],
        task: str,
        session_key: tuple | None = None,
    ) -> Iterator[dict[str, Any]]:
        length = min(len(frames), len(ep_rows))
        if length < 2:
            return
        n, p, stride = self.cfg.num_sample_frames, self.cfg.num_predict_frames, max(1, self.cfg.frame_stride)
        sampler = self._sampler()
        multi_state = bool(
            getattr(self.cfg, "history_horizon_seconds", None) and float(self.cfg.history_horizon_seconds) > 0
        )
        if sampler is not None:
            anchors = sampler.anchors(length, require_full_horizon=True)
            if not anchors:
                return
            self._log_horizon_timing(sampler, n, p, multi_state)
        elif self.cfg.all_moments:
            anchors = list(range(0, max(0, length - 1 - p * stride) + 1, stride))
        else:
            anchors = [max(0, min((n - 1) * stride, length - 1))]

        def clamp(idx: int) -> int:
            return max(0, min(idx, length - 1))

        actions_arr = np.stack(
            [EmbodimentSlots.pack(r.get("action") or [0.0], "egocentric", self.cfg.action_dim) for r in ep_rows[:length]]
        )
        act_tok_encoder = None
        if self.action_vocab is not None:
            from Navik_VLA.data.action_tokens.action_tokenizer import ActionTokenizer

            act_tok_encoder = ActionTokenizer.fit(actions_arr, bins=self.action_vocab.bins)
        states_arr = np.stack(
            [
                EmbodimentSlots.pack(
                    r.get("observation.hands.ee")
                    if r.get("observation.hands.ee") is not None
                    else (r.get("observation.state") or [0.0]),
                    "egocentric",
                    self.cfg.state_dim,
                )
                for r in ep_rows[:length]
            ]
        )

        act_hand_valid: np.ndarray | None = None
        if any(ep_rows[idx].get("observation.hands.valid") is not None for idx in range(length)):
            valid_rows = []
            for idx in range(length):
                raw_v = ep_rows[min(idx + 1, length - 1)].get("observation.hands.valid")
                if raw_v is None or len(raw_v) < 2:
                    valid_rows.append([True, True])
                else:
                    valid_rows.append([float(raw_v[0]) > 0.5, float(raw_v[1]) > 0.5])
            act_hand_valid = np.asarray(valid_rows, dtype=bool)

        rows_have_intrinsics = any(ep_rows[idx].get("observation.intrinsics") is not None for idx in range(length))
        calibration = None
        camera_rows: dict[int, int] = {}
        if self.cfg.camera_source != "none" and not rows_have_intrinsics and getattr(self, "run_geocalib_in_workers", True):
            needed = sorted({idx for t in anchors for idx in self._history_indices(t, length)})
            calibration, camera_rows = self._session_calibration(frames, needed, session_key)

        for t in anchors:
            hist_idx = self._history_indices(t, length)
            if sampler is not None:
                fut_idx = sampler.future_indices(t, length)
                interp_actions, act_valid = sampler.interpolate_actions(actions_arr, t, hand_valid=act_hand_valid)
                actions, action_mask = torch.from_numpy(interp_actions), torch.from_numpy(act_valid).long()
            else:
                fut_idx = [clamp(t + (j + 1) * stride) for j in range(p)]
                act_indices = [t + k for k in range(self.cfg.action_horizon)]
                act_valid = (
                    [1 if (i < length and bool(act_hand_valid[i].any())) else 0 for i in act_indices]
                    if act_hand_valid is not None
                    else [1 if i < length else 0 for i in act_indices]
                )
                actions = torch.from_numpy(actions_arr[[clamp(i) for i in act_indices]])
                action_mask = torch.tensor(act_valid, dtype=torch.long)
            images = torch.stack([frames[i] for i in hist_idx])
            future_frames = torch.stack([frames[i] for i in fut_idx])
            if multi_state:
                states = torch.from_numpy(states_arr[hist_idx])
                state_mask = torch.ones(len(hist_idx), dtype=torch.long)
                state_tags = " ".join([self._state_tok] * len(hist_idx))
            else:
                states = torch.from_numpy(states_arr[t]).unsqueeze(0)
                state_mask = torch.ones(1, dtype=torch.long)
                state_tags = self._state_tok

            action_text = ""
            if self.action_vocab is not None and act_tok_encoder is not None:
                steps = self.cfg.action_token_steps or self.cfg.action_horizon
                action_text = self.action_vocab.text(act_tok_encoder.encode(actions[:steps].numpy()))

            img_tags = self.prompt_template.format_camera_tokens(("ego_cam",), images.size(0), self._image_tok)
            user_body = (
                f"{img_tags} {state_tags} Human egocentric hand demonstration: {task}\n"
                "Observe the human hand manipulation, predict the hand action trajectory and upcoming visual transition."
            )
            asst_body = f"Hand motion: {task}\n{self._world_video_tok * p}{self._action_tok}{action_text}"
            input_ids, attention_mask, labels = self._tokenise_cached(user_body, asst_body)
            camera: dict[str, Any] = {}
            if self.cfg.camera_source != "none":
                native_cam = self._intrinsics_from_rows(ep_rows, hist_idx) if rows_have_intrinsics else None
                if native_cam is not None:
                    camera = native_cam
                elif calibration is not None:
                    camera = {
                        "intrinsics": calibration.intrinsics.expand(len(hist_idx), 3, 3).clone(),
                        "cam_to_ego": calibration.cam_to_ego[[camera_rows[i] for i in hist_idx]],
                    }
                elif session_key is not None:
                    camera = {"session_key": session_key}
            yield {
                **camera,
                "images": images,
                "future_frames": future_frames,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "actions": actions,
                "action_mask": action_mask,
                "action_dim_mask": EmbodimentSlots.mask("egocentric", self.cfg.action_dim),
                "states": states,
                "state_mask": state_mask,
                "num_images": images.size(0),
                "pad_token_id": self.pad_token_id,
            }

    def _clip_windows(self, frames: list[torch.Tensor], task: str) -> Iterator[dict[str, Any]]:
        length = len(frames)
        n, p, stride = self.cfg.num_sample_frames, self.cfg.num_predict_frames, max(1, self.cfg.frame_stride)
        if length < 2:
            return
        anchors = [0] if not self.cfg.all_moments else list(range(0, max(1, length - p * stride), max(1, stride)))
        zeros_state = torch.zeros(1, self.cfg.state_dim, dtype=torch.float32)
        zeros_act = torch.zeros(self.cfg.action_horizon, self.cfg.action_dim, dtype=torch.float32)
        zero_act_mask = torch.zeros(self.cfg.action_horizon, dtype=torch.long)

        for t in anchors:
            hist_idx = [max(0, min(t - (n - 1 - j) * stride, length - 1)) for j in range(n)]
            fut_idx = [max(0, min(t + (j + 1) * stride, length - 1)) for j in range(p)]
            images = torch.stack([frames[i] for i in hist_idx])
            future_frames = torch.stack([frames[i] for i in fut_idx])
            img_tags = self.prompt_template.format_camera_tokens(("ego_cam",), images.size(0), self._image_tok)
            user_body = (
                f"{img_tags} {self._state_tok} Human egocentric hand demonstration: {task}\n"
                "Observe the human hand manipulation and predict the upcoming visual transition."
            )
            asst_body = f"Hand motion: {task}\n{self._world_video_tok * p}"
            input_ids, attention_mask, labels = self._tokenise_cached(user_body, asst_body)
            yield {
                "images": images,
                "future_frames": future_frames,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "actions": zeros_act,
                "action_mask": zero_act_mask,
                "action_dim_mask": EmbodimentSlots.mask("egocentric", self.cfg.action_dim),
                "states": zeros_state,
                "state_mask": torch.zeros(1, dtype=torch.long),
                "num_images": images.size(0),
                "pad_token_id": self.pad_token_id,
            }

    def sample_episode(self, max_frames: int = 120, episode_index: int = 0) -> dict[str, Any] | None:
        """Return uint8 RGB frames, packed states, actions, native FPS, and instruction for one episode."""
        from huggingface_hub import HfApi

        try:
            repo_files = HfApi().list_repo_files(self.repo_id, repo_type="dataset")
        except Exception as exc:
            logger.debug("egocentric sample_episode repo inspect failed: {}", exc)
            return None
        if not any(f.startswith("meta/episodes/") and f.endswith(".parquet") for f in repo_files):
            return None
        _, task_lookup, episodes = self._load_lerobot_v3_metadata(repo_files)
        if not episodes:
            return None
        start_ep = max(0, min(int(episode_index), len(episodes) - 1))
        ordered = episodes[start_ep:] + episodes[:start_ep]
        mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(3, 1, 1)

        for ep in ordered[:8]:
            video_prefix = self._find_video_prefix(ep)
            if video_prefix is None:
                continue
            ep_idx = int(ep["episode_index"])
            ep_split = getattr(self, "episode_split", None)
            if ep_split is not None and not ep_split.includes(f"ego:{ep_idx}"):
                continue
            data_rel = f"data/chunk-{int(ep.get('data/chunk_index', 0)):03d}/file-{int(ep.get('data/file_index', 0)):03d}.parquet"
            vid_rel = f"{video_prefix}/chunk-{int(ep.get(f'{video_prefix}/chunk_index', 0)):03d}/file-{int(ep.get(f'{video_prefix}/file_index', 0)):03d}.mp4"
            from_ts = float(ep.get(f"{video_prefix}/from_timestamp", 0.0))
            to_ts = float(ep.get(f"{video_prefix}/to_timestamp", 1e9))
            ep_len = int(ep.get("length", 64))
            try:
                ep_rows = self._load_episode_rows(data_rel, {}).get(ep_idx, [])
                frames_t = self._decode_mp4_segment(vid_rel, from_ts, to_ts, expected_len=min(max_frames, max(ep_len, len(ep_rows))))
            except Exception:
                continue
            task = self._episode_instruction(ep, ep_rows, task_lookup)
            if not task or not frames_t:
                continue
            length = min(len(frames_t), len(ep_rows), max(1, int(max_frames)))
            rgb_frames = [
                (((frames_t[i].detach().cpu().float() * std + mean).clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8))
                for i in range(length)
            ]
            states_arr = np.stack(
                [EmbodimentSlots.pack(r.get("observation.hands.ee") or [0.0], "egocentric", self.cfg.state_dim) for r in ep_rows[:length]], axis=0
            )
            actions_arr = np.stack(
                [EmbodimentSlots.pack(r.get("action") or [0.0], "egocentric", self.cfg.action_dim) for r in ep_rows[:length]], axis=0
            )
            return {
                "frames": rgb_frames,
                "states": states_arr,
                "actions": actions_arr,
                "action_dim_mask": EmbodimentSlots.mask("egocentric", self.cfg.action_dim).numpy(),
                "instruction": task,
                "task": "egocentric_hand",
                "dataset_label": self.repo_id,
                "fps": int(round(float(getattr(self, "_fps", 30.0) or 30.0))),
            }
        return None
