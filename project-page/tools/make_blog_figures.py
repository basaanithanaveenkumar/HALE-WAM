"""Generate reproducible, data-driven figures for HALE-WAM blog posts.

Run:
    uv run --no-sync python project-page/tools/make_blog_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "blog"

RED = "#b81d2c"
WINE = "#701329"
SLATE = "#4d5873"
BLUE = "#2a78d6"
ORANGE = "#e8590c"
MUTED = "#6f6470"
SAND = "#f6ece9"


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#d9cfcc")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color="#efe5e2", linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_vita_figures() -> None:
    # 1. Toy FLA ablation + timestep-1000 endpoint anomaly (docs/vita_wam_walkthrough.md)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6))

    steps = np.arange(3)
    w = 0.24
    # Action MAE mean across seeds / configs from docs/vita_wam_walkthrough.md
    fla_1 = [0.00395, 0.0565, 0.054]     # mean of seeds 0 & 1 trained at 1 step
    fla_2 = [0.012, 0.0036, 0.025]       # trained at 2 steps
    no_fla = [0.111, 0.109, 0.102]       # mean of seeds 0 & 1 without FLA

    ax1.bar(steps - w, fla_1, width=w, color=RED, label="FLA, trained 1-step")
    ax1.bar(steps, fla_2, width=w, color=BLUE, label="FLA, trained 2-step")
    ax1.bar(steps + w, no_fla, width=w, color=SLATE, alpha=0.85, label="No FLA (avg)")
    ax1.set_yscale("log")
    ax1.set_xticks(steps)
    ax1.set_xticklabels(["1 eval step", "2 eval steps", "10 eval steps"])
    ax1.set_ylabel("Action MAE (log scale, lower better)", color=MUTED, fontsize=9)
    ax1.set_title("Toy task: match eval step count to training", color=WINE, fontsize=10.5, loc="left")
    ax1.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax1)

    t_labels = ["t=500\n(mid-path)", "t=990\n(w=0.05)", "t=1000\n(w=0, eval)"]
    x2 = np.arange(3)
    with_fla_v = [0.0045, 0.012, 0.57]
    no_fla_v = [0.0024, 0.0053, 0.0082]
    ax2.plot(x2, with_fla_v, marker="o", lw=2.4, color=RED, label="With FLA (act MAE 0.0047)")
    ax2.plot(x2, no_fla_v, marker="s", lw=2.0, ls="--", color=SLATE, label="Without FLA (act MAE 0.033)")
    ax2.set_yscale("log")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(t_labels)
    ax2.set_ylabel("Velocity RMS error vs z0−z1", color=MUTED, fontsize=9)
    ax2.set_title("FLA jumps at t=1000 where loss weight is 0", color=WINE, fontsize=10.5, loc="left")
    ax2.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax2)

    _save(fig, ROOT / "vita-wam/figures/vita_fla_ablation.webp")

    # 2. DROID 1-episode accuracy & latency with honest controls (docs/droid_comparison.md)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5))
    models = ["Flow\n(24 steps)", "Flow\n(retrained)", "Plain MLP\n(no flow)", "VITA\n(1 step, all)"]
    mses = [0.0033, 0.0012, 0.000175, 0.000105]
    colors = [SLATE, BLUE, ORANGE, RED]
    bars = ax1.barh(np.arange(len(models)), mses, color=colors, height=0.55)
    ax1.set_xscale("log")
    ax1.set_yticks(np.arange(len(models)))
    ax1.set_yticklabels(models)
    ax1.invert_yaxis()
    ax1.set_xlabel("DROID 1-ep Action MSE (log, lower better)", color=MUTED, fontsize=9)
    ax1.set_title("Deterministic prediction explains most gain", color=WINE, fontsize=10.5, loc="left")
    for b, val in zip(bars, mses):
        ax1.text(val * 1.15, b.get_y() + b.get_height() / 2, f"{val:.5f}", va="center", fontsize=8, color=WINE)
    ax1.set_xlim(5e-5, 1.5e-2)
    _style(ax1)

    lat_labels = ["Flow head\n(24 steps)", "VITA head\n(1 step)", "Flow head\n(1 step)"]
    head_ms = [8.8, 7.5, 0.7]
    backbone_ms = [26.9, 23.0, 24.2]
    idx = np.arange(len(lat_labels))
    ax2.bar(idx, backbone_ms, color="#dfd4d2", width=0.45, label="Backbone pass (ms)")
    ax2.bar(idx, head_ms, bottom=backbone_ms, color=RED, width=0.45, label="Action head (ms)")
    ax2.set_xticks(idx)
    ax2.set_xticklabels(lat_labels)
    ax2.set_ylabel("Batch-1 MPS latency (ms)", color=MUTED, fontsize=9)
    ax2.set_title("GPU latency: backbone dominates single-step heads", color=WINE, fontsize=10.5, loc="left")
    for i, (b_m, h_m) in enumerate(zip(backbone_ms, head_ms)):
        ax2.text(i, b_m + h_m + 0.9, f"{b_m + h_m:.1f} ms", ha="center", fontsize=8.5, color=WINE, fontweight="bold")
    ax2.set_ylim(0, 44)
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax2)

    _save(fig, ROOT / "vita-wam/figures/vita_droid_tradeoff.webp")


def make_meanflow_figures() -> None:
    # 1. Exact curved 2D trajectory vs 1-step Euler tangent vs MeanFlow chord
    t = np.linspace(0, 1, 200)
    # Exact curved path z(t) ending at z(0) = (1, 0) from noise z(1) = (-1, 0)
    x_exact = 1.0 - 2.0 * t
    y_exact = 1.1 * np.sin(np.pi * t)
    # Velocity at t=1: dx/dt = -2, dy/dt = -1.1*pi
    x_euler = np.array([-1.0, 1.0])
    y_euler = np.array([0.0, 1.1 * np.pi])  # step 1 from t=1 -> 0 overshoots high in y
    # 2-step Euler from t=1 -> 0.5 -> 0
    x_euler2 = np.array([-1.0, 0.0, 1.0])
    y_euler2 = np.array([0.0, 0.5 * 1.1 * np.pi, 1.1 * np.pi * 0.5])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    ax1.plot(x_exact, y_exact, color=SLATE, lw=2.5, label="Exact curved flow z(t)")
    ax1.plot(x_euler, y_euler, "--o", color=ORANGE, lw=1.8, markersize=5, label="1-step Euler tangent (overshoots)")
    ax1.plot(x_euler2, y_euler2, ":^", color=BLUE, lw=1.8, markersize=5, label="2-step Euler")
    ax1.annotate("", xy=(1.0, 0.0), xytext=(-1.0, 0.0),
                 arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.6))
    ax1.text(0.0, -0.35, "MeanFlow 1-step chord u(z_1, 0, 1)", ha="center", color=RED, fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("latent coordinate z_x", color=MUTED, fontsize=9)
    ax1.set_ylabel("latent coordinate z_y", color=MUTED, fontsize=9)
    ax1.set_ylim(-0.6, 3.9)
    ax1.set_title("Instantaneous tangent v_t vs average chord u(z_t,r,t)", color=WINE, fontsize=10.5, loc="left")
    ax1.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax1)

    # 2. Measured DROID 5-frame imagination speed vs PSNR (docs/droid_comparison.md)
    configs = ["4 MeanFlow\nsteps/frame", "1 MeanFlow\nstep/frame", "Copy last\nobserved frame"]
    lat_ms = [341, 88, 0]
    psnr = [22.29, 22.28, 21.65]
    x = np.arange(len(configs))
    ax2_t = ax2.twinx()
    b1 = ax2.bar(x[:2] - 0.16, lat_ms[:2], width=0.32, color=RED, label="5-frame GPU latency (ms)")
    b2 = ax2_t.bar(x + 0.16, psnr, width=0.32, color=SLATE, alpha=0.85, label="Future-frame PSNR (dB)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(configs)
    ax2.set_ylabel("GPU inference latency (ms)", color=RED, fontsize=9)
    ax2_t.set_ylabel("PSNR (dB)", color=SLATE, fontsize=9)
    ax2_t.set_ylim(21.0, 22.6)
    ax2.set_ylim(0, 410)
    ax2.set_title("DROID 5-frame world model: 3.8x speedup", color=WINE, fontsize=10.5, loc="left")
    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 8, f"{int(b.get_height())} ms", ha="center", fontsize=8, color=RED, fontweight="bold")
    for b in b2:
        ax2_t.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{b.get_height():.2f}", ha="center", fontsize=8, color=SLATE)
    _style(ax2)
    ax2_t.spines["top"].set_visible(False)

    _save(fig, ROOT / "meanflow/figures/meanflow_chord_and_speed.webp")


def make_alignment_figures() -> None:
    # Exact hale-wam-consistency-dry-run numbers from docs/depth_action_consistency.md
    cams = [
        "ALOHA overhead\n(static)",
        "ALOHA operator\n(static)",
        "ALOHA left wrist\n(moving)",
        "ALOHA right wrist\n(moving)",
        "G1 world\n(static)",
        "G1 head\n(moving)",
    ]
    realized = [0.99, 0.75, 0.25, 0.24, 0.74, 2.06]
    cmd_raw = [2.11, 0.85, 4.49, 4.47, 0.86, 4.62]
    cmd_corr = [1.90, 0.85, 1.01, 1.02, 0.77, 2.76]

    y = np.arange(len(cams))
    h = 0.24
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    ax.barh(y - h, realized, height=h, color=SLATE, label="Realized joints qpos")
    ax.barh(y, cmd_raw, height=h, color="#d8a2a8", label="Commanded actions (raw)")
    ax.barh(y + h, cmd_corr, height=h, color=RED, label="Commanded minus gravity offset")
    ax.axvline(1.5, color=BLUE, ls="--", lw=1.2, label="Free tolerance_cm = 1.5 cm")
    ax.set_yticks(y)
    ax.set_yticklabels(cams)
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute depth residual (cm, lower is tighter kinematic agreement)", color=MUTED, fontsize=9)
    ax.set_title("hale-wam-consistency-dry-run across ALOHA (20 eps) & Unitree G1 (9 eps)", color=WINE, fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax)

    _save(fig, ROOT / "alignment-depth-language-action/figures/fk_residuals_per_camera.webp")


def make_vision_and_lifting_figures() -> None:
    # 1. Encoder params vs token count (docs/vision_encoders_and_validation.md)
    encoders = [
        ("fastvit_t8", 3.17, 49, True),
        ("eva02_tiny", 5.50, 256, True),
        ("vit (built-in)", 10.0, 196, True),
        ("fastvit_sa12", 10.41, 49, True),
        ("dinov2_small", 22.06, 257, False),
        ("convnext_tiny", 27.82, 49, True),
        ("clip", 85.8, 197, False),
        ("siglip", 92.9, 196, False),
        ("siglip2", 92.9, 196, False),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for name, p_m, tok, trainable in encoders:
        col = RED if trainable else SLATE
        marker = "o" if trainable else "s"
        ax1.scatter(p_m, tok, color=col, marker=marker, s=60, zorder=3)
        dy = 8 if name != "siglip2" else -14
        ax1.annotate(name, (p_m, tok), xytext=(4, dy), textcoords="offset points", fontsize=8, color=WINE)
    ax1.set_xscale("log")
    ax1.set_xlabel("Vision encoder parameters (Millions, log)", color=MUTED, fontsize=9)
    ax1.set_ylabel("Output tokens at 224 px", color=MUTED, fontsize=9)
    ax1.set_ylim(20, 290)
    ax1.set_title("Small SOTA vision encoders (red: trainable default)", color=WINE, fontsize=10.5, loc="left")
    _style(ax1)

    # 2. Measured TensorBoard lifting/* collapse checks (MPS runs)
    runs = ["SigLIP +\nBEVFormer", "DINOv2-Small +\nLift-Splat", "LFM3-Omni +\nBEVFormer"]
    ranks = [49.82, 12.04, 10.68]
    ent = [0.9983, 0.7678, 0.9995]
    sim = [0.1388, 0.4853, 0.4798]
    x = np.arange(len(runs))
    ax2_r = ax2.twinx()
    ax2.bar(x - 0.16, ranks, width=0.32, color=RED, label="effective_rank (left)")
    ax2_r.plot(x + 0.16, ent, "o-", color=BLUE, lw=2, label="spatial_energy_entropy (right)")
    ax2_r.plot(x + 0.16, sim, "s--", color=SLATE, lw=1.8, label="token_cosine_sim (right)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(runs)
    ax2.set_ylabel("Effective rank (higher = richer)", color=RED, fontsize=9)
    ax2_r.set_ylabel("Normalized entropy / cos sim [0, 1]", color=BLUE, fontsize=9)
    ax2_r.set_ylim(0, 1.12)
    ax2.set_ylim(0, 62)
    ax2.set_title("TensorBoard lifting/* health diagnostics", color=WINE, fontsize=10.5, loc="left")
    ax2_r.legend(frameon=False, fontsize=7.5, loc="upper right")
    _style(ax2)
    ax2_r.spines["top"].set_visible(False)

    _save(fig, ROOT / "vision-backbones-and-lifting/figures/encoders_and_lifting.webp")


def make_lfm3_figures() -> None:
    # 1. LFM3 LoRA vs frozen parameter budget + smoke losses
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.5))
    configs = ["lfm3-1.7b +\nsiglip + bevformer", "lfm3-1.7b-base +\ndinov2 + lift_splat"]
    trainable = np.array([327.82, 328.09])
    total = np.array([1887.36, 1816.80])
    frozen = total - trainable
    x = np.arange(2)
    ax1.bar(x, trainable, width=0.45, color=RED, label="Trainable (LoRA + proj + lift + heads)")
    ax1.bar(x, frozen, bottom=trainable, width=0.45, color="#dfd4d2", label="Frozen backbone + vision")
    ax1.set_xticks(x)
    ax1.set_xticklabels(configs)
    ax1.set_ylabel("Parameters (Millions)", color=MUTED, fontsize=9)
    ax1.set_ylim(0, 2250)
    ax1.set_title("17–18% trainable parameters under LoRA", color=WINE, fontsize=10.5, loc="left")
    for i, (tr, tot) in enumerate(zip(trainable, total)):
        ax1.text(i, tot + 40, f"{tr:.1f}M / {tot:.0f}M\n({100*tr/tot:.1f}%)", ha="center", fontsize=8, color=WINE)
    ax1.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax1)

    # ALOHA pretrain 4-step MPS bfloat16 streaming loss trajectory (task-534)
    steps = np.array([1, 2, 3, 4])
    lang_loss = np.array([6.0825, 4.8445, 3.9070, 3.7551])
    vis_loss = np.array([3.0623, 2.7889, 2.1530, 2.3784])
    ax2.plot(steps, lang_loss, "o-", color=RED, lw=2.2, label="Language CE loss")
    ax2.plot(steps, vis_loss, "s-", color=BLUE, lw=2.2, label="World-model loss")
    ax2.set_xticks(steps)
    ax2.set_xlabel("ALOHA streaming step (bfloat16 MPS)", color=MUTED, fontsize=9)
    ax2.set_ylabel("Loss", color=MUTED, fontsize=9)
    ax2.set_title("aloha_pretrain.yaml streaming sanity trace", color=WINE, fontsize=10.5, loc="left")
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax2)

    _save(fig, ROOT / "lfm3-backbones-lora/figures/lfm3_lora_and_smoke.webp")

    # 2. LFM3-Omni no-lift vs pre-projector BEVFormer comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4))
    variants = ["Omni (no lift)\ndefault", "Omni + BEVFormer\npre-projector"]
    lat = [16.39, 20.24]
    toks = [49, 36]
    cols = [SLATE, RED]
    b = ax1.bar(np.arange(2), lat, width=0.45, color=cols)
    ax1.set_xticks(np.arange(2))
    ax1.set_xticklabels(variants)
    ax1.set_ylabel("MPS smoke elapsed time (s)", color=MUTED, fontsize=9)
    ax1.set_ylim(0, 25)
    ax1.set_title("Step latency overhead of pre-projector lift", color=WINE, fontsize=10.5, loc="left")
    for bar, t_s in zip(b, lat):
        ax1.text(bar.get_x() + bar.get_width() / 2, t_s + 0.6, f"{t_s:.2f} s", ha="center", fontsize=8.5, color=WINE, fontweight="bold")
    _style(ax1)

    b2 = ax2.bar(np.arange(2), toks, width=0.45, color=cols)
    ax2.set_xticks(np.arange(2))
    ax2.set_xticklabels(variants)
    ax2.set_ylabel("Visual tokens entering Omni projector", color=MUTED, fontsize=9)
    ax2.set_ylim(0, 62)
    ax2.set_title("Native 7x7 merge (49) vs 6x6 BEV grid (36)", color=WINE, fontsize=10.5, loc="left")
    for bar, tk in zip(b2, toks):
        ax2.text(bar.get_x() + bar.get_width() / 2, tk + 1.5, f"{tk} tokens", ha="center", fontsize=8.5, color=WINE, fontweight="bold")
    _style(ax2)

    _save(fig, ROOT / "lfm3-omni/figures/omni_comparison.webp")


def make_streaming_dataset_figure() -> None:
    robots = ["ALOHA bimanual\n(14-DoF)", "Unitree G1\n(29-DoF)", "DROID Franka\n(7-DoF)"]
    pre = np.array([84, 54, 1])
    mid = np.array([35, 22, 0])
    fine = np.array([21, 14, 0])
    x = np.arange(len(robots))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4))
    ax1.bar(x, pre, width=0.45, color=RED, label="pretrain (60%)")
    ax1.bar(x, mid, bottom=pre, width=0.45, color=BLUE, label="midtrain (25%)")
    ax1.bar(x, fine, bottom=pre + mid, width=0.45, color=SLATE, label="finetune (15%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(robots)
    ax1.set_ylabel("Episodes per robot repo", color=MUTED, fontsize=9)
    ax1.set_ylim(0, 160)
    ax1.set_title("Deterministic 60 / 25 / 15 split per Hub repo", color=WINE, fontsize=10.5, loc="left")
    ax1.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax1)

    dofs = [14, 29, 7]
    shards = [10, 7, 3]
    b = ax2.bar(x - 0.16, dofs, width=0.32, color=WINE, label="Joint / action DoF")
    b2 = ax2.bar(x + 0.16, shards, width=0.32, color="#d8a2a8", label="Parquet shards")
    ax2.set_xticks(x)
    ax2.set_xticklabels(robots)
    ax2.set_ylabel("Count", color=MUTED, fontsize=9)
    ax2.set_ylim(0, 35)
    ax2.set_title("Schema separation prevents DoF mixing", color=WINE, fontsize=10.5, loc="left")
    for bar in b:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, f"{int(bar.get_height())}", ha="center", fontsize=8, color=WINE)
    for bar in b2:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, f"{int(bar.get_height())}", ha="center", fontsize=8, color=MUTED)
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax2)

    _save(fig, ROOT / "streaming-robot-datasets/figures/streaming_repos_overview.webp")


def main() -> None:
    make_vita_figures()
    make_meanflow_figures()
    make_alignment_figures()
    make_vision_and_lifting_figures()
    make_lfm3_figures()
    make_streaming_dataset_figure()
    print("Generated all blog figures.")


if __name__ == "__main__":
    main()
