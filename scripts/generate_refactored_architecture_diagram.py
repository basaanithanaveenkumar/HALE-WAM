"""Generate assets/hale_wam_refactored_architecture.png matching hale_wam_architecture.png style."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_PATH = Path("assets/hale_wam_refactored_architecture.png")


def _card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = "#F8FAFC",
    ec: str = "#94A3B8",
    lw: float = 1.6,
    ls: str = "-",
    radius: float = 0.015,
    shadow: bool = True,
    zorder: int = 2,
) -> None:
    if shadow:
        ax.add_patch(
            FancyBboxPatch(
                (x + 0.0025, y - 0.0035),
                w,
                h,
                boxstyle=f"round,pad=0.004,rounding_size={radius}",
                facecolor="#E2E8F0",
                edgecolor="none",
                alpha=0.55,
                zorder=zorder - 1,
            )
        )
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.004,rounding_size={radius}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            zorder=zorder,
        )
    )


def _pill(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    text: str,
    *,
    fc: str = "#2563EB",
    tc: str = "#FFFFFF",
    fontsize: float = 8.2,
    zorder: int = 5,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.002,rounding_size=0.01",
            facecolor=fc,
            edgecolor="none",
            zorder=zorder,
        )
    )
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=tc, zorder=zorder + 1)


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = "#1E293B",
    lw: float = 1.7,
    rad: float = 0.0,
    zorder: int = 4,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6,head_width=3.8",
            color=color,
            linewidth=lw,
            mutation_scale=1.0,
            zorder=zorder,
        )
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(16, 9), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Title & subtitle
    ax.text(0.5, 0.945, "HALE-WAM Refactored Package Architecture", ha="center", va="center", fontsize=22, fontweight="bold", color="#1E293B")
    ax.text(0.5, 0.905, "Modular, Registry-Driven src/Navik_VLA/ Layout with Strict Layer Isolation (Sections 1–8 + 9.7 Logging)", ha="center", va="center", fontsize=11.5, color="#475569")

    # Column headers
    headers = [
        (0.115, "CORE & DATA"),
        (0.355, "NEURAL NETWORKS (nn/)"),
        (0.625, "LOSSES, TRAINING & RL"),
        (0.875, "EVAL, METRICS & CLI"),
    ]
    for cx, label in headers:
        ax.text(cx, 0.85, label, ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1E293B")

    # Column 1: CORE & DATA (Slate)
    _card(ax, 0.03, 0.57, 0.17, 0.22, fc="#F8FAFC", ec="#94A3B8")
    ax.text(0.115, 0.76, "core/", ha="center", va="center", fontsize=12, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(0.115, 0.69, "12 NamedRegistries\nbuilder.py · device.py\nconfig/ · prompts/\nexceptions/ · base_metric", ha="center", va="center", fontsize=8.3, color="#475569", linespacing=1.42, zorder=5)
    _pill(ax, 0.115, 0.605, 0.125, 0.034, "StrictModel YAML", fc="#64748B", fontsize=7.8)

    _card(ax, 0.03, 0.31, 0.17, 0.22, fc="#F8FAFC", ec="#94A3B8")
    ax.text(0.115, 0.495, "data/", ha="center", va="center", fontsize=12, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(0.115, 0.44, "datasets/ (EO, DROID, Sim)\ngeneration/ (DA3, DINO cache)\ncamera/ · action_tokens/", ha="center", va="center", fontsize=8.4, color="#475569", linespacing=1.5, zorder=5)
    _pill(ax, 0.115, 0.345, 0.135, 0.034, "register_data_components", fc="#475569", fontsize=7.4)

    _card(ax, 0.03, 0.11, 0.17, 0.16, fc="#F8FAFC", ec="#94A3B8")
    ax.text(0.115, 0.235, "logging_utils/", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(0.115, 0.18, "loguru + InterceptHandler\nTensorBoardLogger (rank 0)\nGpuUtilizationMonitor", ha="center", va="center", fontsize=8.2, color="#475569", linespacing=1.45, zorder=5)

    # Column 2: NEURAL NETWORKS (Blue grouped container)
    _card(ax, 0.24, 0.11, 0.23, 0.68, fc="#F8FAFC", ec="#94A3B8", lw=1.8, radius=0.02)
    ax.text(0.355, 0.76, "Strict Layer Isolation", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1E3A8A", zorder=5)

    # nn/layers/
    _card(ax, 0.26, 0.56, 0.19, 0.165, fc="#EFF6FF", ec="#60A5FA", shadow=False, zorder=3)
    ax.text(0.355, 0.695, "nn/layers/", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(0.355, 0.648, "attention · embeddings · positional\nmoe · mot · vita · lora_linear", ha="center", va="center", fontsize=8.0, color="#334155", linespacing=1.4, zorder=5)
    _pill(ax, 0.355, 0.59, 0.125, 0.032, "LAYERS (10)", fc="#3B82F6", fontsize=7.8)

    # nn/blocks/
    _card(ax, 0.26, 0.35, 0.19, 0.165, fc="#EFF6FF", ec="#60A5FA", shadow=False, zorder=3)
    ax.text(0.355, 0.485, "nn/blocks/", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(0.355, 0.438, "DiT / Transformer / ACT blocks\nheads · projectors · lifting · kinematics", ha="center", va="center", fontsize=7.9, color="#334155", linespacing=1.4, zorder=5)
    _pill(ax, 0.355, 0.38, 0.125, 0.032, "BLOCKS (18)", fc="#2563EB", fontsize=7.8)

    # nn/models/
    _card(ax, 0.26, 0.14, 0.19, 0.165, fc="#EFF6FF", ec="#3B82F6", shadow=False, zorder=3)
    ax.text(0.355, 0.275, "nn/models/", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(0.355, 0.228, "NavikVLM · DiT · DecoderTransformer\nMoT · VITA · Omni · VisionEncoders", ha="center", va="center", fontsize=7.9, color="#334155", linespacing=1.4, zorder=5)
    _pill(ax, 0.355, 0.17, 0.125, 0.032, "MODELS (7)", fc="#1D4ED8", fontsize=7.8)

    # Downward arrows inside nn/
    _arrow(ax, 0.355, 0.56, 0.355, 0.517, color="#2563EB", lw=1.8)
    _arrow(ax, 0.355, 0.35, 0.355, 0.307, color="#2563EB", lw=1.8)

    # Column 3: LOSSES, TRAINING & RL (Emerald + Amber)
    _card(ax, 0.51, 0.585, 0.23, 0.205, fc="#ECFDF5", ec="#10B981")
    ax.text(0.625, 0.755, "losses/", ha="center", va="center", fontsize=12, fontweight="bold", color="#065F46", zorder=5)
    ax.text(0.625, 0.70, "objectives/ · regularizers/\ncomposite/ (no training/ imports)", ha="center", va="center", fontsize=8.4, color="#065F46", linespacing=1.45, zorder=5)
    _pill(ax, 0.625, 0.62, 0.125, 0.034, "LOSSES (6)", fc="#059669", fontsize=7.8)

    _card(ax, 0.51, 0.36, 0.23, 0.19, fc="#ECFDF5", ec="#10B981")
    ax.text(0.625, 0.515, "training/", ha="center", va="center", fontsize=12, fontweight="bold", color="#065F46", zorder=5)
    ax.text(0.625, 0.455, "LeanTrainer · DDP · EMA\nCheckpointLoader · WarmStart\noptimizers/ (Muon, AdamW)", ha="center", va="center", fontsize=8.3, color="#065F46", linespacing=1.45, zorder=5)
    _pill(ax, 0.625, 0.39, 0.145, 0.032, "OPTIMIZERS & SCHEDULES", fc="#047857", fontsize=7.1)

    _card(ax, 0.51, 0.195, 0.23, 0.13, fc="#FFFBEB", ec="#F59E0B")
    ax.text(0.625, 0.295, "rl/  +  simulation/", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#92400E", zorder=5)
    ax.text(0.625, 0.24, "PPO/GRPO · VLM Judges · FlowActor\nMuJoCo tasks, IK, MenagerieAssets", ha="center", va="center", fontsize=8.1, color="#78350F", linespacing=1.4, zorder=5)

    _card(ax, 0.51, 0.08, 0.23, 0.085, fc="#FFFBEB", ec="#F59E0B")
    ax.text(0.625, 0.132, "dual_system/", ha="center", va="center", fontsize=11, fontweight="bold", color="#92400E", zorder=5)
    ax.text(0.625, 0.098, "System 2 VLM  ->  <ACT>  ->  System 1 Flow", ha="center", va="center", fontsize=7.9, color="#78350F", zorder=5)

    # Column 4: EVAL, METRICS & CLI (Purple dashed group)
    _card(ax, 0.78, 0.11, 0.19, 0.68, fc="#F5F3FF", ec="#A78BFA", lw=1.8, ls="--", radius=0.02)

    _card(ax, 0.80, 0.615, 0.15, 0.14, fc="#FFFFFF", ec="#C4B5FD", shadow=False, zorder=3)
    ax.text(0.875, 0.72, "evaluation/", ha="center", va="center", fontsize=11, fontweight="bold", color="#5B21B6", zorder=5)
    ax.text(0.875, 0.665, "inference · rollouts\nbenchmark · smoke summary", ha="center", va="center", fontsize=7.9, color="#4C1D95", linespacing=1.45, zorder=5)

    _card(ax, 0.80, 0.44, 0.15, 0.145, fc="#FFFFFF", ec="#C4B5FD", shadow=False, zorder=3)
    ax.text(0.875, 0.55, "metrics/", ha="center", va="center", fontsize=11, fontweight="bold", color="#5B21B6", zorder=5)
    ax.text(0.875, 0.495, "quality/ · diagnostics/\nperformance/ (METRICS: 6)", ha="center", va="center", fontsize=7.9, color="#4C1D95", linespacing=1.45, zorder=5)

    _card(ax, 0.80, 0.275, 0.15, 0.135, fc="#FFFFFF", ec="#C4B5FD", shadow=False, zorder=3)
    ax.text(0.875, 0.378, "visualization/", ha="center", va="center", fontsize=10.8, fontweight="bold", color="#5B21B6", zorder=5)
    ax.text(0.875, 0.322, "GIF / MP4 / Showcase\nVISUALIZERS (4)", ha="center", va="center", fontsize=7.9, color="#4C1D95", linespacing=1.45, zorder=5)

    _card(ax, 0.80, 0.14, 0.15, 0.105, fc="#FFFFFF", ec="#C4B5FD", shadow=False, zorder=3)
    ax.text(0.875, 0.212, "cli/  +  hub/", ha="center", va="center", fontsize=10.8, fontweight="bold", color="#5B21B6", zorder=5)
    ax.text(0.875, 0.168, "21 hale-wam-* CLIs\nHF Hub publishers", ha="center", va="center", fontsize=7.8, color="#4C1D95", linespacing=1.4, zorder=5)

    # Cross-column arrows
    _arrow(ax, 0.202, 0.68, 0.238, 0.68, color="#1E293B")
    _arrow(ax, 0.202, 0.42, 0.238, 0.42, color="#1E293B")
    # Route logging_utils -> training cleanly below the nn/ container
    ax.plot([0.202, 0.22, 0.22, 0.49, 0.49, 0.508], [0.19, 0.19, 0.068, 0.068, 0.41, 0.41], color="#64748B", lw=1.4, linestyle="--", zorder=3)
    _arrow(ax, 0.49, 0.41, 0.508, 0.41, color="#64748B", lw=1.4)

    _arrow(ax, 0.472, 0.68, 0.508, 0.68, color="#059669")
    _arrow(ax, 0.472, 0.455, 0.508, 0.455, color="#059669")
    _arrow(ax, 0.472, 0.25, 0.508, 0.25, color="#D97706")

    _arrow(ax, 0.625, 0.585, 0.625, 0.552, color="#059669")
    _arrow(ax, 0.625, 0.36, 0.625, 0.327, color="#D97706")

    _arrow(ax, 0.742, 0.49, 0.778, 0.67, color="#7C3AED", lw=1.6)
    _arrow(ax, 0.742, 0.455, 0.778, 0.51, color="#7C3AED", lw=1.6)
    _arrow(ax, 0.742, 0.26, 0.778, 0.34, color="#7C3AED", lw=1.6)

    # Footer
    ax.text(
        0.5,
        0.032,
        "Refactored src/Navik_VLA/ layout  ·  Sections 1–8 + 9.7 logging  ·  12 registries  ·  0 print() calls  ·  0.000e+00 numerical diff  ·  21 CLI entry points",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#64748B",
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight", pad_inches=0.25, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
