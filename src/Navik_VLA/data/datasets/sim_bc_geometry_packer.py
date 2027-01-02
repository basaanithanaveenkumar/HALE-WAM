"""Geometry, optical-flow, and SE(3) ego-motion packer for simulation BC samples."""

from __future__ import annotations

import numpy as np

from Navik_VLA.data.datasets.sim_camera_track import SimCameraTrack
from Navik_VLA.data.generation.geometry_encoding import (
    MAX_DEPTH_M,
    MIN_DEPTH_M,
    encode_depth,
)


class SimBCGeometryPacker:
    """Packs future depth, normals, residuals, optical flow, and camera ego-motion."""

    @staticmethod
    def se3_twist(pose_prev: np.ndarray, pose_curr: np.ndarray) -> np.ndarray:
        """Relative 6-DoF SE(3) twist ``[dx, dy, dz, rx, ry, rz]`` between two camera poses."""
        import cv2

        rel = np.linalg.inv(pose_prev) @ pose_curr
        trans = rel[:3, 3]
        rvec, _ = cv2.Rodrigues(rel[:3, :3])
        return np.concatenate([trans, rvec.reshape(3)]).astype(np.float32)

    @staticmethod
    def optical_flow(
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        cache: dict[tuple[int, int], np.ndarray],
        key: tuple[int, int],
    ) -> np.ndarray:
        """Compute cached Farneback dense 2-D optical flow normalized by frame size."""
        cached = cache.get(key)
        if cached is not None:
            return cached
        h, w = prev_gray.shape[:2]
        if key[0] == key[1]:
            out = np.zeros((2, h, w), dtype=np.float32)
        else:
            import cv2

            raw = cv2.calcOpticalFlowFarneback(
                prev_gray, curr_gray, None, 0.5, 2, 11, 2, 5, 1.1, 0
            )
            out = np.stack(
                [raw[..., 0] / max(w, 1), raw[..., 1] / max(h, 1)], axis=0
            ).astype(np.float32)
        cache[key] = out
        return out

    @classmethod
    def pack(
        cls,
        *,
        all_tracks: list[SimCameraTrack],
        pred_tracks: list[SimCameraTrack],
        flow_caches: list[dict[tuple[int, int], np.ndarray]],
        anchor: int,
        fut_idx_cam: list[int],
    ) -> dict[str, np.ndarray]:
        """Compute geometry, residual, optical-flow, and ego-motion arrays for one anchor."""
        primary = pred_tracks[0]
        fut_depth = np.concatenate([tr.depth[fut_idx_cam] for tr in pred_tracks], axis=0)
        fut_valid = np.concatenate([tr.valid[fut_idx_cam] for tr in pred_tracks], axis=0)
        fut_norm = np.concatenate([tr.normal[fut_idx_cam] for tr in pred_tracks], axis=0)
        enc_depth = np.where(fut_valid, encode_depth(np.nan_to_num(fut_depth, nan=1.0)), 0.0)
        geom = np.concatenate(
            [
                enc_depth[:, None, :, :],
                np.where(fut_valid[:, None], fut_norm.transpose(0, 3, 1, 2), 0.0),
            ],
            axis=1,
        ).astype(np.float32)

        prev_seq = [anchor, *fut_idx_cam[:-1]]
        opt_flow = np.stack(
            [
                cls.optical_flow(tr.grays[a], tr.grays[b], cache, (a, b))
                for tr, cache in zip(pred_tracks, flow_caches)
                for a, b in zip(prev_seq, fut_idx_cam)
            ],
            axis=0,
        )
        ego_motion = np.stack(
            [
                cls.se3_twist(tr.cam_poses[a], tr.cam_poses[b])
                for tr in pred_tracks
                for a, b in zip(prev_seq, fut_idx_cam)
            ],
            axis=0,
        )
        all_cam_ego_motion = np.stack(
            [
                np.stack(
                    [cls.se3_twist(tr.cam_poses[a], tr.cam_poses[b]) for a, b in zip(prev_seq, fut_idx_cam)],
                    axis=0,
                )
                for tr in all_tracks
            ],
            axis=0,
        )
        depth_now = np.clip(
            np.nan_to_num(primary.depth[anchor], nan=1.0), MIN_DEPTH_M, MAX_DEPTH_M
        ).astype(np.float32)
        enc_depth_now = np.concatenate(
            [
                encode_depth(
                    np.clip(np.nan_to_num(tr.depth[anchor], nan=1.0), MIN_DEPTH_M, MAX_DEPTH_M)
                )[None]
                for tr in pred_tracks
                for _ in fut_idx_cam
            ],
            axis=0,
        ).astype(np.float32)
        depth_residual = np.where(fut_valid, enc_depth - enc_depth_now, 0.0)[:, None, :, :].astype(np.float32)
        return {
            "future_geometry": geom,
            "future_depth_residual": depth_residual,
            "future_valid": fut_valid[:, None].astype(np.float32),
            "future_optical_flow": opt_flow,
            "future_ego_motion": ego_motion,
            "future_all_camera_ego_motion": all_cam_ego_motion,
            "depth_now": depth_now[None, None, :, :],
        }
