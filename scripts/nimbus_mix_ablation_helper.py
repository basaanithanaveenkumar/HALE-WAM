"""Helper CLI for the staged Nimbus pretrain_mix 1-epoch ablation sweep.

Subcommands:
    stage_b   Pick the winning Stage A decoder from train.log and generate Stage B configs.
    stage_c   Generate the Stage C combined_best config using the Stage A winner.
    summarize Write quantitative Markdown summary and qualitative GIF contact sheet.
"""

from __future__ import annotations

import argparse
import copy
import re
from pathlib import Path
from typing import Any

import yaml

from Navik_VLA.core.config.run_config import load_vla_config

STAGE_A_ARMS = ("patch_linear", "conv_decoder", "dino_latent_decoder")
ALL_ARMS = (
    "patch_linear",
    "conv_decoder",
    "dino_latent_decoder",
    "motion_weighted",
    "temporal_curriculum",
    "combined_best",
)
EXP_ROOT = Path("outputs/experiments")
CONFIG_ROOT = Path("configs/nimbus")
WINNER_FILE = EXP_ROOT / "nimbus_mix_ablation_winner.txt"

_MAIN_RE = re.compile(
    r"Step\s+(\d+)/(\d+)\s+\|\s+lang=([0-9.eE+-]+)\s+act=([0-9.eE+-]+)\s+vis=([0-9.eE+-]+)"
    r"\s*\(flow_mse=([0-9.eE+-]+)\s+perc=([0-9.eE+-]+)\s+ssim=([0-9.eE+-]+)\s+temp=([0-9.eE+-]+)\)"
    r"\s+total=([0-9.eE+-]+)"
)
_WM_RE = re.compile(
    r"world_model:\s+rgb=([0-9.eE+-]+)\s+dino=([0-9.eE+-]+)\s+depth=([0-9.eE+-]+)"
)
_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+)")


def _parse_log(log_path: Path) -> dict[str, Any] | None:
    """Parse step-level and world_model-level metrics from a train.log file."""
    if not log_path.is_file():
        return None
    main_rows: list[dict[str, float]] = []
    wm_rows: list[dict[str, float]] = []
    first_ts: str | None = None
    last_ts: str | None = None
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ts_m = _TS_RE.match(line)
        if ts_m:
            if first_ts is None:
                first_ts = ts_m.group(1)
            last_ts = ts_m.group(1)
        m = _MAIN_RE.search(line)
        if m:
            main_rows.append(
                {
                    "step": float(m.group(1)),
                    "total_steps": float(m.group(2)),
                    "lang": float(m.group(3)),
                    "act": float(m.group(4)),
                    "vis": float(m.group(5)),
                    "flow_mse": float(m.group(6)),
                    "perc": float(m.group(7)),
                    "ssim": float(m.group(8)),
                    "temp": float(m.group(9)),
                    "total": float(m.group(10)),
                }
            )
            continue
        w = _WM_RE.search(line)
        if w:
            wm_rows.append(
                {
                    "rgb": float(w.group(1)),
                    "dino": float(w.group(2)),
                    "depth": float(w.group(3)),
                }
            )
    if not main_rows:
        return None

    def _avg(rows: list[dict[str, float]], key: str) -> float:
        vals = [r[key] for r in rows if key in r]
        return sum(vals) / len(vals) if vals else float("nan")

    tail_main = main_rows[-min(10, len(main_rows)) :]
    tail_wm = wm_rows[-min(10, len(wm_rows)) :] if wm_rows else []
    keys_main = ("total", "vis", "ssim", "perc", "temp", "act", "lang")
    keys_wm = ("rgb", "dino", "depth")
    return {
        "n_logged": len(main_rows),
        "last_step": int(main_rows[-1]["step"]),
        "total_steps": int(main_rows[-1]["total_steps"]),
        "first_ts": first_ts,
        "last_ts": last_ts,
        "epoch_avg": {**{k: _avg(main_rows, k) for k in keys_main}, **{k: _avg(wm_rows, k) for k in keys_wm}},
        "final_avg": {**{k: _avg(tail_main, k) for k in keys_main}, **{k: _avg(tail_wm, k) for k in keys_wm}},
    }


def _wall_minutes(first_ts: str | None, last_ts: str | None) -> str:
    if not first_ts or not last_ts:
        return "-"
    from datetime import datetime

    fmt = "%Y-%m-%d %H:%M:%S.%f"
    try:
        dt = (datetime.strptime(last_ts, fmt) - datetime.strptime(first_ts, fmt)).total_seconds()
        return f"{dt / 60.0:.1f} min"
    except ValueError:
        return "-"


def _clone_arm(winner: str, arm_name: str, mutate_fn, *, config_prefix: str, exp_prefix: str) -> Path:
    base_cfg = yaml.safe_load((CONFIG_ROOT / f"{config_prefix}_{winner}.yaml").read_text())
    cfg = copy.deepcopy(base_cfg)
    out_dir = f"outputs/experiments/{exp_prefix}_{arm_name}"
    cfg["variant"] = f"navik_vla_{exp_prefix}_{arm_name}"
    cfg["model"]["world_model"]["ego_motion_enabled"] = False
    cfg["train"]["checkpoint"]["dir"] = out_dir
    cfg["logging"]["tensorboard_dir"] = f"{out_dir}/tb"
    mutate_fn(cfg)
    out_path = CONFIG_ROOT / f"{config_prefix}_{arm_name}.yaml"
    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    load_vla_config(out_path)
    print(f"Validated {out_path} -> {out_dir}")
    return out_path


def _temporal_curriculum_dict() -> dict[str, Any]:
    return {
        "enabled": True,
        "horizon_curriculum_enabled": True,
        "short_horizon_frames": 2,
        "warmup_fraction": 0.30,
        "cooldown_fraction": 0.10,
        "variable_dt_enabled": True,
        "phase1_dt_choices": [0.25, 0.4, 0.5],
        "phase2_dt_choices": [0.5, 0.75, 1.0],
        "eval_dt_seconds": 0.5,
    }


def cmd_stage_b(config_prefix: str, exp_prefix: str) -> None:
    best_arm = "patch_linear"
    best_vis = float("inf")
    winner_file = EXP_ROOT / f"{exp_prefix}_winner.txt"
    for arm in STAGE_A_ARMS:
        parsed = _parse_log(EXP_ROOT / f"{exp_prefix}_{arm}" / "train.log")
        if parsed is None:
            print(f"[stage_b] missing/empty log for {arm}")
            continue
        vis = parsed["final_avg"]["vis"]
        print(f"[stage_b] {arm}: final_avg vis={vis:.4f} (n={parsed['n_logged']})")
        if vis < best_vis:
            best_vis = vis
            best_arm = arm
    winner_file.parent.mkdir(parents=True, exist_ok=True)
    winner_file.write_text(best_arm + "\n")
    print(f"[stage_b] Stage A winner: {best_arm} (final_avg vis={best_vis:.4f})")

    def _enable_motion(cfg: dict[str, Any]) -> None:
        cfg["model"]["world_model"]["motion_loss_alpha"] = 4.0
        cfg["model"]["world_model"]["motion_loss_tau"] = 0.15

    def _enable_curriculum(cfg: dict[str, Any]) -> None:
        cfg["data"]["temporal_curriculum"] = _temporal_curriculum_dict()

    _clone_arm(best_arm, "motion_weighted", _enable_motion, config_prefix=config_prefix, exp_prefix=exp_prefix)
    _clone_arm(best_arm, "temporal_curriculum", _enable_curriculum, config_prefix=config_prefix, exp_prefix=exp_prefix)


def cmd_stage_c(config_prefix: str, exp_prefix: str) -> None:
    winner_file = EXP_ROOT / f"{exp_prefix}_winner.txt"
    winner = winner_file.read_text().strip() if winner_file.is_file() else "patch_linear"
    print(f"[stage_c] Using Stage A winner: {winner}")

    def _enable_both(cfg: dict[str, Any]) -> None:
        cfg["model"]["world_model"]["motion_loss_alpha"] = 4.0
        cfg["model"]["world_model"]["motion_loss_tau"] = 0.15
        cfg["data"]["temporal_curriculum"] = _temporal_curriculum_dict()

    _clone_arm(winner, "combined_best", _enable_both, config_prefix=config_prefix, exp_prefix=exp_prefix)


def _find_rollout_gif(arm_dir: Path) -> Path | None:
    for name in ("rollout_model_view.gif", "rollout_task.gif", "quadrant.gif"):
        candidate = arm_dir / name
        if candidate.is_file():
            return candidate
    found = sorted(arm_dir.rglob("*.gif"))
    return found[0] if found else None


def _build_contact_sheet(out_path: Path, exp_prefix: str) -> None:
    from PIL import Image, ImageDraw

    rows: list[tuple[str, list[Image.Image]]] = []
    target_h = 224
    for arm in ALL_ARMS:
        gif_path = _find_rollout_gif(EXP_ROOT / f"{exp_prefix}_{arm}")
        if gif_path is None:
            continue
        try:
            with Image.open(gif_path) as im:
                n = getattr(im, "n_frames", 1)
                idxs = [0, n // 2, max(0, n - 1)]
                frames = []
                for i in idxs:
                    im.seek(i)
                    fr = im.convert("RGB")
                    w = max(1, int(fr.width * target_h / max(1, fr.height)))
                    frames.append(fr.resize((w, target_h)))
                rows.append((f"{arm} ({gif_path.name})", frames))
        except Exception as exc:
            print(f"[summarize] failed reading {gif_path}: {exc}")

    if not rows:
        print("[summarize] no GIFs found for contact sheet")
        return

    row_w = max(sum(f.width for f in fs) + 16 for _, fs in rows)
    header_h = 26
    sheet = Image.new("RGB", (row_w, len(rows) * (target_h + header_h)), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    y = 0
    for label, frames in rows:
        draw.text((8, y + 6), label, fill=(240, 240, 245))
        x = 8
        for fr in frames:
            sheet.paste(fr, (x, y + header_h))
            x += fr.width + 4
        y += target_h + header_h
    sheet.save(out_path)
    print(f"[summarize] saved qualitative contact sheet -> {out_path}")


def cmd_summarize(exp_prefix: str) -> None:
    lines = [
        "# Nimbus `pretrain_mix` 1-Epoch Ablation Summary",
        "",
        "## Final-Window Average (Last 10 Logged Steps)",
        "",
        "| Arm | Steps | Wall | Total | Vis | RGB | DINO | Depth | SSIM | Perc | Temp | Act | Lang |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    epoch_lines = [
        "",
        "## Full-Epoch Average",
        "",
        "| Arm | Steps | Wall | Total | Vis | RGB | DINO | Depth | SSIM | Perc | Temp | Act | Lang |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ALL_ARMS:
        parsed = _parse_log(EXP_ROOT / f"{exp_prefix}_{arm}" / "train.log")
        if parsed is None:
            row = f"| `{arm}` | missing | - | - | - | - | - | - | - | - | - | - | - |"
            lines.append(row)
            epoch_lines.append(row)
            continue
        wall = _wall_minutes(parsed["first_ts"], parsed["last_ts"])
        steps = f"{parsed['last_step']}/{parsed['total_steps']}"
        f = parsed["final_avg"]
        e = parsed["epoch_avg"]
        lines.append(
            f"| `{arm}` | {steps} | {wall} | {f['total']:.4f} | {f['vis']:.4f} | {f['rgb']:.4f} | "
            f"{f['dino']:.4f} | {f['depth']:.4f} | {f['ssim']:.4f} | {f['perc']:.4f} | {f['temp']:.4f} | "
            f"{f['act']:.4f} | {f['lang']:.4f} |"
        )
        epoch_lines.append(
            f"| `{arm}` | {steps} | {wall} | {e['total']:.4f} | {e['vis']:.4f} | {e['rgb']:.4f} | "
            f"{e['dino']:.4f} | {e['depth']:.4f} | {e['ssim']:.4f} | {e['perc']:.4f} | {e['temp']:.4f} | "
            f"{e['act']:.4f} | {e['lang']:.4f} |"
        )
    summary_path = EXP_ROOT / f"{exp_prefix}_summary.md"
    summary_path.write_text("\n".join(lines + epoch_lines) + "\n")
    print(f"[summarize] saved quantitative summary -> {summary_path}")
    _build_contact_sheet(EXP_ROOT / f"{exp_prefix}_contact_sheet.png", exp_prefix)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("stage_b", "stage_c", "summarize"))
    parser.add_argument("--config-prefix", default="ablation_mix")
    parser.add_argument("--exp-prefix", default="nimbus_mix_ablation")
    args = parser.parse_args()
    if args.cmd == "stage_b":
        cmd_stage_b(args.config_prefix, args.exp_prefix)
    elif args.cmd == "stage_c":
        cmd_stage_c(args.config_prefix, args.exp_prefix)
    else:
        cmd_summarize(args.exp_prefix)


if __name__ == "__main__":
    main()
