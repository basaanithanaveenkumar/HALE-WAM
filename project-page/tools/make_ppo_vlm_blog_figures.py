"""Figures of the "PPO with a VLM reward" blog post, from real run output.

    PYTHONPATH=src python project-page/tools/make_ppo_vlm_blog_figures.py \
        --metrics <run>/metrics.jsonl --fidelity vlm_fidelity.json \
        --out project-page/blog/ppo-vlm-reward/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RED = "#b81d2c"
INK = "#35171a"
MUTED = "#6f6470"
SLATE = "#4d5873"
SAND = "#f6ece9"


def style(ax) -> None:
    """Match the project page: no top/right spines, muted ticks, light grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#d9cfcc")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color="#efe5e2", linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, path: Path) -> None:
    """Save at two sizes: a wide webp and a 2x png fallback is unnecessary here."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def clip_objective(out: Path) -> None:
    """The clipped surrogate: why PPO stops paying for big policy changes."""
    ratio = np.linspace(0.2, 2.0, 400)
    epsilon = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharex=True)
    for ax, advantage, colour in ((axes[0], 1.0, RED), (axes[1], -1.0, SLATE)):
        unclipped = ratio * advantage
        clipped = np.clip(ratio, 1 - epsilon, 1 + epsilon) * advantage
        ax.plot(ratio, unclipped, color=colour, linewidth=1.2, alpha=0.45, linestyle="--")
        ax.plot(ratio, np.minimum(unclipped, clipped) if advantage > 0 else np.maximum(unclipped, clipped),
                color=colour, linewidth=2.4)
        ax.axvline(1 - epsilon, color=MUTED, linewidth=0.8, linestyle=":")
        ax.axvline(1 + epsilon, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_title("good action (advantage +1)" if advantage > 0 else "bad action (advantage −1)",
                     color=INK, fontsize=11, loc="left")
        ax.set_xlabel("ratio = new policy / old policy", color=MUTED, fontsize=9)
        style(ax)
    axes[0].set_ylabel("what the update is paid", color=MUTED, fontsize=9)
    axes[0].annotate("no gain past 1.2", xy=(1.45, 1.0), xytext=(1.3, 0.55), fontsize=8.5, color=MUTED,
                     arrowprops=dict(arrowstyle="->", color=MUTED, linewidth=0.8))
    fig.suptitle("PPO's clipped objective (dashed: without the clip)", color=INK, fontsize=12, x=0.01, ha="left")
    save(fig, out / "clip_objective.webp")


def learning_curve(metrics: Path, out: Path, random_return: float) -> None:
    """Evaluation return against environment steps, with the random baseline."""
    rows = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
    train = [row for row in rows if row["kind"] == "train"]
    eval_rows = [row for row in rows if row["kind"] == "eval"]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.plot([r["steps"] / 1000 for r in train], [r["episode_return"] for r in train],
            color="#e2b3ad", linewidth=1.2, label="during training (moving average)")
    ax.plot([r["steps"] / 1000 for r in eval_rows], [r["mean_return"] for r in eval_rows],
            color=RED, linewidth=2.2, marker="o", markersize=4, label="evaluation")
    ax.axhline(random_return, color=SLATE, linewidth=1.0, linestyle="--")
    ax.annotate(f"random policy {random_return:.0f}", xy=(4, random_return), xytext=(4, random_return - 150),
                fontsize=9, color=SLATE)
    last = eval_rows[-1]
    ax.annotate(f"{last['mean_return']:.0f} ± {last['std_return']:.1f}",
                xy=(last["steps"] / 1000, last["mean_return"]),
                xytext=(last["steps"] / 1000 - 62, last["mean_return"] - 90),
                fontsize=9.5, color=RED, fontweight="bold")
    ax.set_xlabel("environment steps (thousands)", color=MUTED, fontsize=9)
    ax.set_ylabel("episode return", color=MUTED, fontsize=9)
    ax.set_xlim(0, None)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    style(ax)
    save(fig, out / "ppo_learning.webp")


def fidelity(fidelity_json: Path, out: Path) -> None:
    """P(yes) against the simulator's bar height, one panel per camera."""
    report = json.loads(fidelity_json.read_text())
    cases = report["cases"]
    fig, axes = plt.subplots(1, len(cases), figsize=(9.6, 3.6), sharey=True)
    threshold = 0.15  # metres: above this the simulator says the bar is lifted
    labels = {
        "observation.images.wrist_image_left": "left wrist camera",
        "observation.images.exterior_image_1_left": "fixed exterior camera",
    }
    for ax, case in zip(np.atleast_1d(axes), cases):
        curve = np.array(case["curve"])
        height, prob = curve[:, 1], curve[:, 2]
        ax.scatter(height, prob, s=10, color=RED, alpha=0.55, linewidth=0)
        ax.axvline(threshold, color=MUTED, linestyle=":", linewidth=0.9)
        ax.set_title(f"{labels.get(case['view'], case['view'])}\nAUC {case['auc']:.2f} · ρ {case['spearman']:.2f}",
                     color=INK, fontsize=10.5, loc="left")
        ax.set_xlabel("true bar height above the table (m)", color=MUTED, fontsize=9)
        style(ax)
    np.atleast_1d(axes)[0].set_ylabel("reward model: P(\"Yes\")", color=MUTED, fontsize=9)
    fig.suptitle("A vision-language model's verdict against the simulator", color=INK, fontsize=12,
                 x=0.01, ha="left")
    save(fig, out / "vlm_fidelity.webp")


def latency(fidelity_json: Path, out: Path, steps_per_second: float) -> None:
    """How many reward checks per second the two kinds of reward can answer."""
    report = json.loads(fidelity_json.read_text())
    seconds = float(np.mean([case["seconds_per_query"] for case in report["cases"]]))
    fig, ax = plt.subplots(figsize=(6.8, 2.5))
    names = ["hand-shaped simulator reward", "vision-language reward"]
    values = [np.log10(steps_per_second), np.log10(1.0 / seconds)]
    colours = [SLATE, RED]
    ax.barh(names, values, color=colours, height=0.5)
    for name, value, raw in zip(names, values, [steps_per_second, 1.0 / seconds]):
        ax.text(value + 0.12, name, f"{raw:,.0f} / s" if raw > 10 else f"{raw:.1f} / s",
                va="center", fontsize=10, color=INK, fontweight="bold")
    ax.set_xlim(0, 4.6)
    ax.set_xlabel("reward evaluations per second, log scale (10⁰ = 1, 10³ = 1,000)", color=MUTED, fontsize=9)
    ax.set_xticks(range(5), ["1", "10", "100", "1,000", "10,000"])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=10)
    style(ax)
    ax.grid(axis="y", visible=False)
    save(fig, out / "reward_latency.webp")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--metrics", type=Path, required=True, help="metrics.jsonl of the PPO run")
    parser.add_argument("--fidelity", type=Path, required=True, help="vlm_fidelity.json of the probe")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--random-return", type=float, default=28.9)
    parser.add_argument("--steps-per-second", type=float, default=4520.0)
    args = parser.parse_args()
    clip_objective(args.out)
    learning_curve(args.metrics, args.out, args.random_return)
    fidelity(args.fidelity, args.out)
    latency(args.fidelity, args.out, args.steps_per_second)


if __name__ == "__main__":
    main()
