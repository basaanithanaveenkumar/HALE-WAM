"""Figures of the "sharp geometry" blog post, all from real outputs.

    python project-page/tools/make_geometry_blog_figures.py labels   --data outputs/data --out <figures>
    python project-page/tools/make_geometry_blog_figures.py training --checkpoint <run>/halo_vla_epoch20.pt \
        --log <run>/train.log --data outputs/data --out <figures>

``labels`` needs Depth Anything 3 and MuJoCo 4 (ALOHA scenes); ``training`` needs a trained
depth-and-normal checkpoint. Images are WebP (lossless for diagrams, high quality for photos).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont

DEPTH_COLOURS = colormaps["magma_r"]  # near = bright, far = dark purple


def depth_picture(
    depth: np.ndarray, low: float, high: float, valid: np.ndarray | None = None
) -> np.ndarray:
    """Metres -> RGB, on a log scale shared by every panel that is compared."""
    t = (np.log(np.clip(depth, 1e-3, None)) - np.log(low)) / (np.log(high) - np.log(low))
    rgb = (DEPTH_COLOURS(np.clip(t, 0, 1))[..., :3] * 255).astype(np.uint8)
    if valid is not None:
        rgb[~valid] = (246, 240, 238)
    return rgb


def normal_picture(normal: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Unit normals -> RGB, the usual way: x -> red, y -> green, towards the camera -> blue."""
    rgb = ((normal * np.array([1, -1, -1]) + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    if valid is not None:
        rgb[~valid] = (246, 240, 238)
    return rgb


def font(size: int):
    from matplotlib import get_data_path

    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"), size)


def labelled_row(
    panels: list[np.ndarray], names: list[str], size: int = 300, gap: int = 14
) -> Image.Image:
    """Panels side by side with a caption strip under each."""
    width = len(panels) * size + (len(panels) - 1) * gap
    sheet = Image.new("RGB", (width, size + 40), (253, 248, 246))
    draw = ImageDraw.Draw(sheet)
    for i, (panel, name) in enumerate(zip(panels, names, strict=True)):
        x = i * (size + gap)
        sheet.paste(Image.fromarray(panel).resize((size, size), Image.Resampling.NEAREST), (x, 0))
        draw.text((x + size / 2, size + 20), name, (53, 23, 26), font(17), anchor="mm")
    return sheet


def zoom(panel: np.ndarray, box: tuple[int, int, int, int], size: int = 300) -> np.ndarray:
    """A crop enlarged with nearest-neighbour, so every pixel stays visible."""
    y0, x0, y1, x1 = box
    return np.asarray(
        Image.fromarray(panel[y0:y1, x0:x1]).resize((size, size), Image.Resampling.NEAREST)
    )


def labels_figures(data: Path, menagerie: Path, out: Path) -> dict:
    from Halo_VLA.data_gen.benchmark import SimDepthScenes
    from Halo_VLA.data_gen.geometry_encoding import LOG_DEPTH_CENTER, LOG_DEPTH_SCALE
    from Halo_VLA.data_gen.teachers import DA3Teacher
    from Halo_VLA.metrics.geometry import BoundaryF1

    numbers: dict = {}
    # 1. A simulator frame: the true depth next to DA3 at the frame size and at 2x.
    frame = SimDepthScenes(str(data / "sim_code/code"), str(menagerie)).frames("aloha", 3, seed=1)[
        2
    ]
    plain = DA3Teacher(upscale=1).infer(frame.rgb[None])
    sharp = DA3Teacher(upscale=2).infer(frame.rgb[None])
    valid = np.isfinite(frame.depth)
    scale = lambda d: d * np.median(frame.depth / d)  # noqa: E731  (same scale as the truth)
    low, high = np.percentile(frame.depth, [2, 98])
    pictures = {
        "camera": frame.rgb,
        "truth": depth_picture(frame.depth, low, high),
        "plain": depth_picture(scale(plain.depth[0]), low, high),
        "sharp": depth_picture(scale(sharp.depth[0]), low, high),
        "truth_normal": normal_picture(frame.normal),
        "plain_normal": normal_picture(plain.normal[0]),
        "sharp_normal": normal_picture(sharp.normal[0]),
    }
    for name in (
        "truth",
        "plain",
        "sharp",
    ):  # the full frames the post shows; the rest go into close-ups
        Image.fromarray(pictures[name]).resize((448, 448), Image.Resampling.NEAREST).save(
            out / f"sim_{name}.webp", lossless=True
        )
    # the gripper region, where depth jumps from the arm to the table
    edges = np.abs(np.diff(np.log(frame.depth), axis=1)) > np.log(1.1)
    ys, xs = np.nonzero(edges)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    box = (max(cy - 28, 0), max(cx - 28, 0), max(cy - 28, 0) + 56, max(cx - 28, 0) + 56)
    # the crop gets its own colour range, so small depth steps are visible
    y0, x0, y1, x1 = box
    # each estimate is scaled to the true depth inside the crop: the figure compares shapes and edges
    inside = (slice(y0, y1), slice(x0, x1))
    local = lambda d: d * np.median(frame.depth[inside] / d[inside])  # noqa: E731
    metres = {"truth": frame.depth, "plain": local(plain.depth[0]), "sharp": local(sharp.depth[0])}
    crop_low, crop_high = np.percentile(frame.depth[y0:y1, x0:x1], [1, 99])
    crop = {k: depth_picture(v, crop_low, crop_high) for k, v in metres.items()}
    labelled_row(
        [zoom(frame.rgb, box)] + [zoom(crop[k], box) for k in ("truth", "plain", "sharp")],
        ["camera", "true depth", "DA3 at 224 px", "DA3 at 2x + median pick"],
    ).save(out / "sim_zoom.webp", lossless=True)
    labelled_row(
        [zoom(pictures[k], box) for k in ("truth_normal", "plain_normal", "sharp_normal")],
        ["true normals", "DA3 at 224 px", "DA3 at 2x + median pick"],
    ).save(out / "sim_zoom_normals.webp", lossless=True)
    numbers["sim_frame_f1"] = {
        "plain": BoundaryF1.depth(plain.depth[0], frame.depth, valid & plain.valid[0]),
        "sharp": BoundaryF1.depth(sharp.depth[0], frame.depth, valid & sharp.valid[0]),
    }

    # 2. The DROID episode: camera, DA3 depth and normals, as a looping strip (the hero).
    episode = "observation.images.exterior_image_1_left/episode_000000_224"
    root = data / "droid_one_episode_geometry"
    frames = np.load(root / "frames" / f"{episode}.npy", mmap_mode="r")
    depth = np.exp(
        np.load(root / f"{episode}_da3_depth.npy", mmap_mode="r").astype(np.float32)
        * LOG_DEPTH_SCALE
        + LOG_DEPTH_CENTER
    )
    normal = np.load(root / f"{episode}_da3_normal.npy", mmap_mode="r").astype(np.float32) / 127
    trusted = np.load(root / f"{episode}_da3_valid.npy", mmap_mode="r")
    low, high = np.percentile(depth[trusted], [2, 98])
    strip = [
        labelled_row(
            [
                np.asarray(frames[t]),
                depth_picture(depth[t], low, high, trusted[t]),
                normal_picture(normal[t], trusted[t]),
            ],
            ["what the camera sees", "depth (near = bright)", "surface normals"],
            size=280,
        )
        for t in range(0, len(frames), 3)
    ]
    strip[0].save(
        out / "droid_hero.webp",
        save_all=True,
        append_images=strip[1:],
        duration=200,
        loop=0,
        quality=88,
    )

    # 3. DA3 against the earlier MoGe-2 labels on the same DROID frames (no ground truth here).
    moge = np.exp(
        np.load(root / f"{episode}_moge2_depth.npy", mmap_mode="r").astype(np.float32)
        * LOG_DEPTH_SCALE
        + LOG_DEPTH_CENTER
    )
    moge_valid = np.load(root / f"{episode}_moge2_valid.npy", mmap_mode="r")
    agreement = [
        BoundaryF1.depth(depth[t], moge[t], trusted[t] & moge_valid[t])
        for t in range(0, len(frames), 5)
    ]

    def strength(d: np.ndarray, v: np.ndarray) -> float:
        """Mean size of the horizontal log-depth steps between trusted neighbours."""
        steps = [
            np.abs(np.diff(np.log(d[t]), axis=1))[v[t][:, 1:] & v[t][:, :-1]].mean()
            for t in range(0, len(d), 5)
        ]
        return float(np.mean(steps))

    numbers["droid"] = {
        "boundary_f1_da3_vs_moge2": float(np.nanmean(agreement)),
        "mean_log_depth_step_da3": strength(depth, trusted),
        "mean_log_depth_step_moge2": strength(moge, moge_valid),
        "valid_share_da3": float(np.mean(trusted)),
        "valid_share_moge2": float(np.mean(moge_valid)),
    }
    return numbers


def training_figures(checkpoint: Path, log: Path, data: Path, out: Path) -> dict:
    import torch

    from Halo_VLA.data_gen.geometry_encoding import decode_depth
    from Halo_VLA.dataloader.droid_dataset import build_droid_dataloader
    from Halo_VLA.inference.model_loader import load_model

    # 1. Loss curves from the log.
    pattern = re.compile(r"Step (\d+)/\d+ \| lang=[\d.]+ act=[\d.]+ vis=([\d.]+)")
    geometry = re.compile(
        r"geometry: depth=([\d.]+) depth_grad=([\d.]+) depth_ms=([\d.]+) normal=([\d.]+) normal_ms=([\d.]+)"
    )
    curves = []
    for line in log.read_text().splitlines():
        if m := pattern.search(line):
            curves.append({"vis": float(m.group(2))})
        elif (g := geometry.search(line)) and curves:
            curves[-1].update(
                dict(
                    zip(
                        ("depth", "depth_grad", "depth_ms", "normal", "normal_ms"),
                        map(float, g.groups()),
                        strict=True,
                    )
                )
            )
    for index, point in enumerate(curves):
        point["step"] = (index + 1) * 25
    (out / "training_curves.json").write_text(json.dumps(curves))

    # 2. Predicted next frames against the teacher's labels, for a few moments.
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, config = load_model(str(checkpoint), device)
    loader = build_droid_dataloader(
        data_root=str(data / "droid_one_episode"),
        batch_size=1,
        num_workers=0,
        img_size=config.img_size,
        max_seq_len=256,
        action_dim=config.action_dim,
        state_dim=config.state_dim,
        num_sample_frames=3,
        num_predict_frames=config.num_visual_predict_frames,
        frame_stride=5,
        shuffle=False,
        max_samples=1,
        action_horizon=config.action_chunk_size,
        geometry_cache_dir=str(data / "droid_one_episode_geometry"),
        geometry_teacher="da3",
    )
    dataset = loader.dataset
    rows = []
    torch.manual_seed(0)
    for index in np.linspace(0, len(dataset) - 1, 8).round().astype(int):
        batch = loader.collate_fn([dataset[int(index)]])
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        with torch.no_grad():
            _, _, context, queries = model(
                batch["images"],
                batch["input_ids"],
                batch["attention_mask"],
                batch["states"],
                batch["image_mask"],
            )
            future = model.predict_visual_future(
                batch["images"],
                context,
                num_frames=config.num_visual_predict_frames,
                world_video_query_hiddens=queries,
                image_mask=batch["image_mask"],
            )
        label_depth = decode_depth(batch["future_geometry"][0, 0, :1])[0].cpu().numpy()
        label_normal = batch["future_geometry"][0, 0, 1:].permute(1, 2, 0).cpu().numpy()
        valid = batch["future_valid"][0, 0, 0].cpu().numpy() > 0.5
        low, high = np.percentile(label_depth[valid], [2, 98])
        camera = batch["future_frames"][0, 0].permute(1, 2, 0).cpu().numpy() * np.array(
            config.img_std
        ) + np.array(config.img_mean)
        rows.append(
            labelled_row(
                [
                    (camera.clip(0, 1) * 255).astype(np.uint8),
                    depth_picture(label_depth, low, high, valid),
                    depth_picture(future["depth"][0, 0, 0].cpu().numpy(), low, high),
                    normal_picture(label_normal, valid),
                    normal_picture(future["normal"][0, 0].permute(1, 2, 0).cpu().numpy()),
                ],
                [
                    "next camera frame",
                    "teacher depth",
                    "predicted depth",
                    "teacher normals",
                    "predicted normals",
                ],
                size=220,
            )
        )
    rows[0].save(
        out / "training_predictions.webp",
        save_all=True,
        append_images=rows[1:],
        duration=900,
        loop=0,
        quality=90,
    )
    return {"curve_points": len(curves)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=("labels", "training"))
    parser.add_argument("--data", type=Path, default=Path("outputs/data"))
    parser.add_argument("--menagerie", type=Path, default=Path("ext_pkgs/mujoco_menagerie"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument(
        "--out", type=Path, default=Path("project-page/blog/sharp-geometry/figures")
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.what == "labels":
        numbers = labels_figures(args.data, args.menagerie, args.out)
    else:
        numbers = training_figures(args.checkpoint, args.log, args.data, args.out)
    print(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main()
