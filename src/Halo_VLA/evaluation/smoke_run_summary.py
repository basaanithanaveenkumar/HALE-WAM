"""Post-run verification and summary report for Nimbus 3-stage smoke overfit runs."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

_EPOCH_RE = re.compile(
    r"=== Epoch (?P<epoch>\d+) done .*?avg lang=(?P<lang>[0-9.]+)\s+"
    r"act=(?P<act>[0-9.]+)\s+vis=(?P<vis>[0-9.]+)\s+total=(?P<total>[0-9.]+)"
)


@dataclass(frozen=True)
class StageMetricSummary:
    """Parsed convergence, GPU utilization, and visualization status for one stage."""

    stage: str
    output_dir: Path
    passed: bool
    summary_line: str
    gpu_line: str
    artifacts: tuple[Path, ...]
    missing_artifacts: tuple[Path, ...]


class SmokeRunSummary:
    """Verifies overfit loss drops, RL task success, GPU telemetry, and GIF artifacts."""

    VLA_ARTIFACTS = (
        "quadrant.gif",
        "rollout_model_view.gif",
        "world_model_action.gif",
        "rollout_task.gif",
        "attention_rollout.gif",
    )
    RL_ARTIFACTS = (
        "quadrant.gif",
        "rollout_model_view.gif",
        "world_model_action.gif",
        "rollout_task.gif",
        "attention_rollout.gif",
    )

    @staticmethod
    def parse_epoch_losses(log_path: Path) -> list[dict[str, float]]:
        """Extract per-epoch average ``lang/act/vis/total`` losses from ``train.log``."""
        if not log_path.is_file():
            return []
        rows: list[dict[str, float]] = []
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            match = _EPOCH_RE.search(line)
            if match:
                rows.append(
                    {
                        "epoch": float(match.group("epoch")),
                        "lang": float(match.group("lang")),
                        "act": float(match.group("act")),
                        "vis": float(match.group("vis")),
                        "total": float(match.group("total")),
                    }
                )
        return rows

    @staticmethod
    def format_gpu_line(gpu_json: Path) -> str:
        """Render a compact one-line GPU utilization & gap summary from ``gpu_utilization.json``."""
        if not gpu_json.is_file():
            return "GPU: no gpu_utilization.json"
        data = json.loads(gpu_json.read_text(encoding="utf-8"))
        avg = float(data.get("overall_avg_gpu_pct", data.get("overall_avg_gpu_util_pct", 0.0)))
        gap_pct = float(data.get("overall_gap_pct", 0.0))
        if "peak_vram_gib" in data:
            peak_gib = float(data.get("peak_vram_gib", 0.0))
        else:
            peak_gib = float(data.get("peak_vram_mib", 0.0)) / 1024.0
        if "total_vram_gib" in data:
            total_gib = max(0.0, float(data.get("total_vram_gib", 0.0)))
        else:
            total_gib = max(0.0, float(data.get("total_vram_mib", 0.0)) / 1024.0)
        wall_s = float(data.get("total_wall_s", 0.0))
        return (
            f"GPU: avg={avg:.1f}% gap(<{data.get('gap_threshold_pct', 20):.0f}%)={gap_pct:.1f}% "
            f"VRAM={peak_gib:.2f}/{total_gib:.2f} GiB wall={wall_s:.1f}s"
        )

    @classmethod
    def _latest_vis_artifacts(cls, out_dir: Path, names: tuple[str, ...]) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
        found: list[Path] = []
        missing: list[Path] = []
        vis_dirs = sorted(out_dir.glob("vis_epoch*"), key=lambda p: p.stat().st_mtime, reverse=True)
        for name in names:
            direct = out_dir / name
            if direct.is_file():
                found.append(direct)
                continue
            fallback = next((vd / name for vd in vis_dirs if (vd / name).is_file()), None)
            if fallback is not None:
                found.append(fallback)
            else:
                missing.append(direct)
        return tuple(found), tuple(missing)

    @classmethod
    def summarize_vla_stage(cls, stage: str, out_dir: Path) -> StageMetricSummary:
        """Inspect a Stage 1/2 checkpoint directory for overfit drop, GPU table, and GIFs."""
        epochs = cls.parse_epoch_losses(out_dir / "train.log")
        found, missing = cls._latest_vis_artifacts(out_dir, cls.VLA_ARTIFACTS)
        gpu_line = cls.format_gpu_line(out_dir / "gpu_utilization.json")
        if len(epochs) >= 2:
            e0, e1 = epochs[0], epochs[-1]
            drop = ((e0["total"] - e1["total"]) / max(1e-8, e0["total"])) * 100.0
            summary_line = (
                f"Epoch {int(e0['epoch'])}->{int(e1['epoch'])} | "
                f"total: {e0['total']:.3f} -> {e1['total']:.3f} ({drop:+.1f}%) | "
                f"act: {e0['act']:.3f} -> {e1['act']:.3f} | "
                f"vis: {e0['vis']:.3f} -> {e1['vis']:.3f}"
            )
            overfit_ok = e1["total"] < e0["total"]
        elif len(epochs) == 1:
            e0 = epochs[0]
            summary_line = (
                f"Epoch {int(e0['epoch'])} | total={e0['total']:.3f} act={e0['act']:.3f} vis={e0['vis']:.3f}"
            )
            overfit_ok = True
        else:
            summary_line = "No epoch metrics found in train.log"
            overfit_ok = False
        return StageMetricSummary(
            stage=stage,
            output_dir=out_dir,
            passed=overfit_ok and len(missing) == 0,
            summary_line=summary_line,
            gpu_line=gpu_line,
            artifacts=found,
            missing_artifacts=missing,
        )

    @classmethod
    def summarize_rl_stage(
        cls, stage: str, out_dir: Path, *, require_success: bool = True
    ) -> StageMetricSummary:
        """Inspect a Stage 3 PPO/GRPO output directory for task success, GPU telemetry, and GIFs."""
        found, missing = cls._latest_vis_artifacts(out_dir, cls.RL_ARTIFACTS)
        gpu_line = cls.format_gpu_line(out_dir / "gpu_utilization.json")
        results_path = out_dir / "results.json"
        if not results_path.is_file():
            return StageMetricSummary(
                stage=stage,
                output_dir=out_dir,
                passed=False,
                summary_line="Missing results.json",
                gpu_line=gpu_line,
                artifacts=found,
                missing_artifacts=missing,
            )
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        before = payload.get("before", {})
        after = payload.get("after", {})
        hist = payload.get("history", [])
        b_succ = float(before.get("success_rate", 0.0))
        a_succ = float(after.get("success_rate", 0.0))
        b_lift = float(before.get("max_lift", 0.0)) * 100.0
        a_lift = float(after.get("max_lift", 0.0)) * 100.0
        a_final = float(after.get("final_lift", 0.0)) * 100.0
        peak_train_succ = max((float(r.get("success_rate", 0.0)) for r in hist), default=a_succ)
        summary_line = (
            f"Iters={len(hist)} | Before: lift={b_lift:.1f}cm succ={b_succ:.0%} | "
            f"After: max_lift={a_lift:.1f}cm final={a_final:.1f}cm succ={a_succ:.0%} "
            f"(peak_train={peak_train_succ:.0%})"
        )
        rl_ok = (a_succ > 0.0) if require_success else True
        return StageMetricSummary(
            stage=stage,
            output_dir=out_dir,
            passed=rl_ok and len(missing) == 0,
            summary_line=summary_line,
            gpu_line=gpu_line,
            artifacts=found,
            missing_artifacts=missing,
        )

    @classmethod
    def verify_run(
        cls,
        *,
        tier: str,
        pretrain_cfg_name: str = "pretrain",
        algo: str = "ppo",
        stages: tuple[str, ...] = ("pretrain", "midtrain", "rl"),
        require_rl_success: bool = True,
        exp_root: Path = Path("outputs/experiments"),
    ) -> list[StageMetricSummary]:
        """Verify all requested smoke stages and print a clickable verification table."""
        summaries: list[StageMetricSummary] = []
        if "pretrain" in stages:
            pre_suffix = "pretrain_mix" if pretrain_cfg_name == "pretrain_mix" else "pretrain"
            summaries.append(cls.summarize_vla_stage("Stage 1 Pretrain", exp_root / f"{tier}_{pre_suffix}"))
        if "midtrain" in stages:
            summaries.append(cls.summarize_vla_stage("Stage 2 Midtrain", exp_root / f"{tier}_midtrain"))
        if "rl" in stages:
            summaries.append(
                cls.summarize_rl_stage(
                    f"Stage 3 RL ({algo.upper()})",
                    exp_root / f"{tier}_{algo}",
                    require_success=require_rl_success,
                )
            )

        logger.info("=" * 92)
        logger.info("  HALE-WAM Nimbus Smoke Overfit & Visualization Report ({})", tier)
        logger.info("=" * 92)
        for item in summaries:
            badge = "PASS" if item.passed else "FAIL"
            logger.info("[{}] {} ({})", badge, item.stage, item.output_dir)
            logger.info("  Metrics: {}", item.summary_line)
            logger.info("  {}", item.gpu_line)
            for art in item.artifacts:
                logger.info("  GIF: {}", art.resolve())
            for miss in item.missing_artifacts:
                logger.error("  MISSING GIF: {}", miss.resolve())

        prog = exp_root / f"{tier}_stage_progression.gif"
        if prog.is_file():
            logger.info("  Stage Progression Film: {}", prog.resolve())
        logger.info("=" * 92)
        return summaries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Nimbus 3-stage smoke overfit outputs.")
    parser.add_argument("--tier", default="nimbus_smoke")
    parser.add_argument("--pretrain-cfg", default="pretrain")
    parser.add_argument("--algo", default="ppo")
    parser.add_argument("--stage", default="all", choices=("all", "pretrain", "midtrain", "rl", "verify"))
    parser.add_argument("--require-rl-success", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    stages = ("pretrain", "midtrain", "rl") if args.stage in ("all", "verify") else (args.stage,)
    results = SmokeRunSummary.verify_run(
        tier=args.tier,
        pretrain_cfg_name=args.pretrain_cfg,
        algo=args.algo,
        stages=stages,
        require_rl_success=args.require_rl_success,
    )
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
