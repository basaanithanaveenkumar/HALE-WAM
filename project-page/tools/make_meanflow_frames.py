"""Writes the frames of the MeanFlow demo on the project page.

One moment of the DROID episode, the same starting noise for both models: the flow-matching
checkpoint is sampled with Euler steps (instantaneous velocity) and the MeanFlow checkpoint with
MeanFlow steps (average velocity), for 1 to 12 steps. Every intermediate state is stored in a sprite
sheet per model, with a manifest of sheet positions and the PSNR of each state against the
recorded frame.

Needs the step-study modules (``Halo_VLA.visualization.stepstudy``) and the two checkpoints of
``configs/droid_one_episode_{flow_matching,meanflow}.yaml``. Run from the repository root:

    PYTHONPATH=src python project-page/tools/make_meanflow_frames.py \
        --flow_matching_ckpt outputs/experiments/step_study_flow_matching/halo_vla_epoch250.pt \
        --mean_flow_ckpt outputs/experiments/step_study_meanflow/halo_vla_epoch250.pt \
        --droid_data_root outputs/data/droid_one_episode
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from Halo_VLA.dataloader.droid_dataset import build_droid_dataloader
from Halo_VLA.device import get_device
from Halo_VLA.inference import load_model
from Halo_VLA.models.visual_prediction.mean_flow import MeanFlow
from Halo_VLA.visualization.showcase.image_conversion import to_rgb
from Halo_VLA.visualization.stepstudy.model_conditioner import ModelConditioner

MAX_STEPS = 12  # the slider's range
CELL = 192  # pixels per stored frame


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR in dB between two 8-bit images."""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0**2 / mse))


def euler_path(velocity, noise: torch.Tensor, steps: int) -> list[torch.Tensor]:
    """Euler steps on the instantaneous velocity: the states after 0 .. ``steps`` steps."""
    times = torch.linspace(0.0, 1.0, steps + 1, device=noise.device)
    x, path = noise, [noise]
    for k in range(steps):
        now = times[k].expand(noise.shape[0])
        x = x + (times[k + 1] - times[k]) * velocity(x, now, now)
        path.append(x)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--flow_matching_ckpt", required=True)
    parser.add_argument("--mean_flow_ckpt", required=True)
    parser.add_argument("--droid_data_root", required=True)
    parser.add_argument("--moment", type=int, default=0, help="index of the dataset moment")
    parser.add_argument("--frame", type=int, default=1, help="which of the future frames to show")
    parser.add_argument("--seed", type=int, default=7, help="seed of the shared starting noise")
    parser.add_argument("--output", default="project-page/assets/meanflow")
    args = parser.parse_args()

    device = get_device()
    flow_model, _ = load_model(args.flow_matching_ckpt, device)
    mean_model, config = load_model(args.mean_flow_ckpt, device)
    loader = build_droid_dataloader(
        args.droid_data_root, batch_size=1, img_size=config.img_size, action_dim=config.action_dim,
        state_dim=config.state_dim, num_sample_frames=3, frame_stride=5,
        num_predict_frames=config.num_visual_predict_frames, action_horizon=config.action_chunk_size,
        max_samples=1, shuffle=False,
    )
    dataset = loader.dataset
    batch = loader.collate_fn([dataset[args.moment]])
    velocity = {
        "euler": ModelConditioner(flow_model, dataset.tokenizer, device).velocity_for(batch),
        "mean": ModelConditioner(mean_model, dataset.tokenizer, device).velocity_for(batch),
    }
    noise = torch.randn(batch["future_frames"][0].shape, generator=torch.Generator().manual_seed(args.seed)).to(device)
    recorded = to_rgb(batch["future_frames"][0, args.frame])
    shown = lambda z: to_rgb(z[args.frame])  # noqa: E731

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"cell": CELL, "maxSteps": MAX_STEPS, "seed": args.seed, "moment": args.moment, "frame": args.frame,
                "psnr": {"euler": {}, "mean": {}}}
    noise_image = shown(noise)
    manifest["noisePsnr"] = psnr(noise_image, recorded)
    for mode in ("euler", "mean"):
        # Row n-1 holds the states after 1 .. n steps of an n-step run; the last row's first cell is the noise.
        sheet = Image.new("RGB", (CELL * MAX_STEPS, CELL * (MAX_STEPS + 1)))
        sheet.paste(Image.fromarray(noise_image).resize((CELL, CELL), Image.LANCZOS), (0, CELL * MAX_STEPS))
        for steps in range(1, MAX_STEPS + 1):
            with torch.no_grad():
                if mode == "euler":
                    path = euler_path(velocity[mode], noise, steps)
                else:
                    path = [x for _, x in MeanFlow.trajectory(velocity[mode], noise, steps)]
            images = [shown(x) for x in path]
            manifest["psnr"][mode][str(steps)] = [round(psnr(img, recorded), 2) for img in images[1:]]
            for k, img in enumerate(images[1:]):
                sheet.paste(Image.fromarray(img).resize((CELL, CELL), Image.LANCZOS), (CELL * k, CELL * (steps - 1)))
        sheet.save(out / f"{mode}.webp", quality=72, method=6)
        print(f"{mode}: {(out / f'{mode}.webp').stat().st_size / 1e6:.2f} MB")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("final PSNR at 12 steps:", manifest["psnr"]["euler"]["12"][-1], manifest["psnr"]["mean"]["12"][-1])
    print("wrote", out)


if __name__ == "__main__":
    main()
