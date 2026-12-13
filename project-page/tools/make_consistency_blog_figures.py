"""Figures and data of the "depth-action consistency" blog post, all from real replay output.

    PYTHONPATH=src python project-page/tools/make_consistency_blog_figures.py \\
        --aloha outputs/data/aloha_bimanual_replay --g1 outputs/data/g1_humanoid_replay \\
        --run <training run dir with train.log> [--run_multi <dir>] --out project-page/blog/depth-action-consistency/figures
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from make_geometry_blog_figures import depth_picture, labelled_row  # noqa: E402

from Halo_VLA.data_gen.geometry_encoding import LOG_DEPTH_CENTER, LOG_DEPTH_SCALE  # noqa: E402
from Halo_VLA.models.consistency import MovingCameraConsistency  # noqa: E402

WRIST = "observation.images.wrist_image_left"
CAMERAS = {
    "observation.images.exterior_image_1_left": "overhead (fixed)",
    "observation.images.exterior_image_2_left": "operator view (fixed)",
    "observation.images.wrist_image_left": "left wrist (moves)",
    "observation.images.wrist_image_right": "right wrist (moves)",
}


def frame(root: Path, camera: str, episode: int, index: int) -> np.ndarray:
    video = root / "videos" / "chunk-000" / camera / f"episode_{episode:06d}.mp4"
    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, bgr = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {index} of {video}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def depth(root: Path, camera: str, episode: int) -> np.ndarray:
    path = root / "geometry" / camera / f"episode_{episode:06d}_224_sim_depth.npy"
    return np.exp(
        np.load(path, mmap_mode="r").astype(np.float32) * LOG_DEPTH_SCALE + LOG_DEPTH_CENTER
    )


def valid(root: Path, camera: str, episode: int) -> np.ndarray:
    return np.load(
        root / "geometry" / camera / f"episode_{episode:06d}_224_sim_valid.npy", mmap_mode="r"
    )


def cameras_figure(root: Path, out: Path, episode: int = 1, index: int = 110) -> None:
    rows = []
    for camera, name in CAMERAS.items():
        d, v = depth(root, camera, episode), valid(root, camera, episode)
        low, high = np.percentile(d[index][v[index]], [2, 98])
        rows.append(
            (
                name,
                frame(root, camera, episode, index),
                depth_picture(d[index], low, high, v[index]),
            )
        )
    top = labelled_row([r[1] for r in rows], [r[0] for r in rows], size=260)
    bottom = labelled_row([r[2] for r in rows], ["depth (near = bright)"] * len(rows), size=260)
    sheet = Image.new("RGB", (top.width, top.height + bottom.height), (253, 248, 246))
    sheet.paste(top, (0, 0))
    sheet.paste(bottom, (0, top.height))
    sheet.save(out / "cameras.webp", lossless=True)


def wrist_strip(root: Path, out: Path, episode: int = 1) -> None:
    d, v = depth(root, WRIST, episode), valid(root, WRIST, episode)
    low, high = np.percentile(d[v], [2, 98])
    frames = []
    for t in range(0, len(d), 3):
        frames.append(
            labelled_row(
                [frame(root, WRIST, episode, t), depth_picture(d[t], low, high, v[t])],
                [f"left wrist camera, step {t}", "its depth"],
                size=300,
            )
        )
    frames[0].save(
        out / "wrist_strip.webp",
        save_all=True,
        append_images=frames[1:],
        duration=200,
        loop=0,
        quality=88,
    )


def axis_angle_scale(rotation: np.ndarray, share: float) -> np.ndarray:
    """``rotation`` turned by ``share`` of its angle (about the same axis)."""
    angle = np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))
    if angle < 1e-8:
        return np.eye(3)
    axis = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    ) / (2 * np.sin(angle))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    a = angle * share
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def warp_figure(root: Path, out: Path, episode: int = 1, ahead: int = 5) -> dict:
    """A real wrist pair: today's depth, the future depth, and the residual after the warp with the
    true motion and with half of it."""
    d, v = depth(root, WRIST, episode), valid(root, WRIST, episode)
    poses = np.load(root / "kinematics" / f"episode_{episode:06d}.npz")[
        WRIST
    ]  # [T, 4, 4] world poses
    shift = np.linalg.norm(poses[ahead:, :3, 3] - poses[:-ahead, :3, 3], axis=1)
    t = int(np.argmax(shift[: int(0.7 * len(shift))]))
    relative = np.linalg.inv(poses[t]) @ poses[t + ahead]  # future camera in today's camera
    half = relative.copy()
    half[:3, :3], half[:3, 3] = axis_angle_scale(relative[:3, :3], 0.5), relative[:3, 3] * 0.5
    cameras = json.loads((root / "meta" / "cameras.json").read_text())
    k = torch.tensor(
        [c for c in cameras if c["key"] == WRIST][0]["intrinsics"], dtype=torch.float32
    )[None]
    now = torch.where(
        torch.tensor(v[t])[None, None], torch.tensor(d[t])[None, None], torch.zeros(1, 1, 224, 224)
    )
    future = torch.tensor(d[t + ahead])[None, None]
    rule = MovingCameraConsistency(tolerance=0.0, dynamic_threshold=0.03)
    pictures, numbers = [], {
        "step": t,
        "ahead": ahead,
        "motion_cm": float(100 * np.linalg.norm(relative[:3, 3])),
    }
    low, high = np.percentile(d[t][v[t]], [2, 98])
    pictures += [
        depth_picture(d[t], low, high, v[t]),
        depth_picture(d[t + ahead], low, high, v[t + ahead]),
    ]
    for name, transform in (("true motion", relative), ("half of it", half)):
        residual, keep, _ = rule.residual_map(
            now, future, k, torch.tensor(transform, dtype=torch.float32)[None]
        )
        r = residual[0, 0].numpy() * 100  # cm
        shown = np.clip((r + 8) / 16, 0, 1)
        colours = (
            cv2.applyColorMap((shown * 255).astype(np.uint8), cv2.COLORMAP_COOL)[..., ::-1]
        ).copy()
        colours[~keep[0, 0].numpy()] = (240, 234, 232)
        pictures.append(colours)
        numbers[name] = {
            "mean_abs_cm": float(np.abs(r)[keep[0, 0].numpy()].mean()),
            "kept": float(keep.float().mean()),
        }
    labelled_row(
        pictures,
        [
            f"depth now (step {t})",
            f"depth at step {t + ahead}",
            "residual, true motion",
            "residual, half the motion",
        ],
        size=250,
    ).save(out / "warp.webp", lossless=True)
    return numbers


def training_curves(log: Path, out: Path, name: str) -> dict:
    action = re.compile(r"Epoch (\d+) \| Step (\d+)/(\d+) \| lang=[\d.]+ act=([\d.]+)")
    term = re.compile(r"depth-action consistency: loss=([\d.]+) .*weight=([\d.]+)")
    points, current = [], None
    for line in log.read_text().splitlines():
        if m := action.search(line):
            epoch, step, per = int(m.group(1)), int(m.group(2)), int(m.group(3))
            current = {"step": (epoch - 1) * per + step, "act": float(m.group(4))}
        elif (c := term.search(line)) and current is not None:
            current.update(consistency=float(c.group(1)), weight=float(c.group(2)))
            points.append(current)
            current = None
    (out / f"training_{name}.json").write_text(json.dumps(points))
    return {"points": len(points), "steps": points[-1]["step"] if points else 0}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--aloha", type=Path, required=True)
    p.add_argument("--g1", type=Path)
    p.add_argument("--run", type=Path)
    p.add_argument("--run_multi", type=Path)
    p.add_argument(
        "--out", type=Path, default=Path("project-page/blog/depth-action-consistency/figures")
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    numbers = {}
    cameras_figure(args.aloha, args.out)
    wrist_strip(args.aloha, args.out)
    numbers["warp"] = warp_figure(args.aloha, args.out)
    dry = {"aloha": json.loads((args.aloha / "meta" / "dry_run.json").read_text())}
    if args.g1:
        dry["g1"] = json.loads((args.g1 / "meta" / "dry_run.json").read_text())
    (args.out / "dry_run.json").write_text(json.dumps(dry, indent=1))
    for name, run in (("wrist", args.run), ("multicam", args.run_multi)):
        if run:
            numbers[name] = training_curves(
                run / "train.log" if (run / "train.log").exists() else run, args.out, name
            )
    print(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main()
