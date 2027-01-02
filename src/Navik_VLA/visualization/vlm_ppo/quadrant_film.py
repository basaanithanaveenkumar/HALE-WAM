"""Default 4-quadrant (2x2) layout for VLM-rewarded PPO rollouts."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from Navik_VLA.core.exceptions import DatasetNotFoundError  # noqa: E402
from Navik_VLA.visualization.rollout.model_view_film import BOXES, HEIGHT, WIDTH  # noqa: E402
from Navik_VLA.visualization.rollout.panel import Panel  # noqa: E402
from Navik_VLA.visualization.showcase import palette as color  # noqa: E402
from Navik_VLA.visualization.showcase.fonts import get_font  # noqa: E402


class QuadrantFilm:
    """Renders ``quadrant.gif`` and ``quadrant.png`` from a trained VLM-PPO run folder."""

    SCORE_BEFORE, SCORE_AFTER = "#8d99ae", "#2a78d6"
    LIFT_BEFORE, LIFT_AFTER = "#f4a261", "#e8590c"

    def render(self, run_dir: str | Path, path: str | Path) -> Path:
        """Write an animated 2x2 GIF at ``path`` plus a final PNG frame beside it."""
        run_path = Path(run_dir)
        before = self._load(run_path / "before.npz")
        after = self._load(run_path / "after.npz")
        results = self._read_json(run_path / "results.json")
        fidelity = self._read_json(run_path / "fidelity.json")
        top_lift = max(10.0, max(float(before["lifts"].max()), float(after["lifts"].max())) * 100 * 1.15)

        count = min(len(before["frames"]), len(after["frames"]))
        frames = [self._frame(before, after, results, fidelity, k, top_lift) for k in range(count)]

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        durations = [260] * max(len(frames) - 1, 0) + [1800]
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0)
        frames[-1].save(out.with_suffix(".png"))
        return out

    @staticmethod
    def _load(path: Path) -> dict[str, np.ndarray]:
        if not path.is_file():
            raise DatasetNotFoundError(f"no episode at {path}; run the train stage first")
        with np.load(path) as data:
            return {key: data[key] for key in data.files}

    @staticmethod
    def _read_json(path: Path) -> dict | None:
        return json.loads(path.read_text()) if path.is_file() else None

    def _frame(
        self,
        before: dict,
        after: dict,
        results: dict | None,
        fidelity: dict | None,
        k: int,
        top_lift: float,
    ) -> Image.Image:
        picture = Image.new("RGB", (WIDTH, HEIGHT), color.PAGE)
        draw = ImageDraw.Draw(picture)
        step = int(after["score_steps"][k]) + 1
        judge_name = (results or {}).get("config", {}).get("judge", {}).get("name", "vlm_judge")
        model_id = (results or {}).get("config", {}).get("judge", {}).get("model_id", "")
        draw.text((20, 18), "HALE-WAM · VLM PPO 4-Quadrant", color.INK, get_font(26, bold=True))
        draw.text(
            (WIDTH - 20, 27),
            f"{judge_name} ({model_id})  ·  env step {step}",
            color.HEADING,
            get_font(16),
            anchor="ra",
        )

        self._draw_camera(Panel(picture, BOXES["past"]), before, after, k)
        self._draw_reward(Panel(picture, BOXES["future"]), before, after, k)
        self._draw_prompt_and_fidelity(Panel(picture, BOXES["language"]), results, fidelity)
        self._draw_lift(Panel(picture, BOXES["actions"]), before, after, results, k, top_lift)
        return picture

    def _draw_camera(self, panel: Panel, before: dict, after: dict, k: int) -> None:
        panel.card("1  CAMERA VIEW", color.VIDEO, "before PPO (left) vs after PPO (right)")
        panel.image(before["frames"][k], 24, 78, 270, color.VIDEO.pale)
        panel.text(24, 360, f"Before PPO  (score={before['scores'][k]:.3f})", 14, color.HEADING)
        panel.image(after["frames"][k], 320, 78, 270, color.VIDEO.strong)
        panel.text(320, 360, f"After PPO   (score={after['scores'][k]:.3f})", 14, color.VIDEO.strong, bold=True)

    def _draw_reward(self, panel: Panel, before: dict, after: dict, k: int) -> None:
        panel.card("2  VLM REWARD", color.FUTURE, "judge score along rollout")
        chart = self._line_chart(
            steps_a=before["score_steps"][: k + 1] + 1,
            vals_a=before["scores"][: k + 1],
            steps_b=after["score_steps"][: k + 1] + 1,
            vals_b=after["scores"][: k + 1],
            xmax=int(after["score_steps"][-1]) + 1,
            ylim=(0.0, 1.0),
            ylabel="judge score",
            col_a=self.SCORE_BEFORE,
            col_b=self.SCORE_AFTER,
        )
        panel.picture.paste(chart, (panel.left + 16, panel.top + 56))

    def _draw_prompt_and_fidelity(
        self, panel: Panel, results: dict | None, fidelity: dict | None
    ) -> None:
        panel.card("3  JUDGE & FIDELITY", color.TEXT, "reward prompt & Spearman probe")
        cfg = (results or {}).get("config", {})
        task = cfg.get("task", {}).get("instruction", "Lift the orange bar above the grey post.")
        judge = cfg.get("judge", {})
        panel.text(18, 60, "TASK INSTRUCTION & JUDGE", 13, color.SOFT, bold=True)
        panel.paragraph(
            24,
            84,
            f"Task: {task}\nJudge: {judge.get('name', 'vlm_rating')} · model: {judge.get('model_id', 'smolvlm2_256m')}",
            560,
            size=15,
        )
        panel.text(18, 196, "PROBE & A/B METRICS", 13, color.SOFT, bold=True)
        lines = []
        if fidelity:
            scores = np.asarray(fidelity.get("scores", [0.0]))
            lines.append(
                f"Probe Spearman: {fidelity.get('spearman', float('nan')):.3f}  |  "
                f"AUC: {fidelity.get('auc', float('nan')):.3f}  |  "
                f"range: {scores.min():.3f}-{scores.max():.3f}"
            )
        if results:
            b, a = results.get("before", {}), results.get("after", {})
            lines.append(
                f"Before PPO: score {b.get('judge_score', 0):.3f} | "
                f"max lift {b.get('max_lift', 0)*100:.1f} cm | success {b.get('success_rate', 0)*100:.0f}%"
            )
            lines.append(
                f"After PPO:  score {a.get('judge_score', 0):.3f} | "
                f"max lift {a.get('max_lift', 0)*100:.1f} cm | success {a.get('success_rate', 0)*100:.0f}%"
            )
        panel.paragraph(24, 224, "\n".join(lines) or "no probe/results metadata", 560, size=15)

    def _draw_lift(
        self, panel: Panel, before: dict, after: dict, results: dict | None, k: int, top_lift: float
    ) -> None:
        panel.card("4  BAR LIFT (CM)", color.ACTION, "physical height before vs after PPO")
        lift_a = before["lifts"][before["score_steps"][: k + 1]] * 100
        lift_b = after["lifts"][after["score_steps"][: k + 1]] * 100
        chart = self._line_chart(
            steps_a=before["score_steps"][: k + 1] + 1,
            vals_a=lift_a,
            steps_b=after["score_steps"][: k + 1] + 1,
            vals_b=lift_b,
            xmax=int(after["score_steps"][-1]) + 1,
            ylim=(-1.0, top_lift),
            ylabel="true bar lift (cm)",
            col_a=self.LIFT_BEFORE,
            col_b=self.LIFT_AFTER,
        )
        panel.picture.paste(chart, (panel.left + 16, panel.top + 56))

    @staticmethod
    def _line_chart(
        *,
        steps_a: np.ndarray,
        vals_a: np.ndarray,
        steps_b: np.ndarray,
        vals_b: np.ndarray,
        xmax: int,
        ylim: tuple[float, float],
        ylabel: str,
        col_a: str,
        col_b: str,
    ) -> Image.Image:
        fig, ax = plt.subplots(figsize=(5.84, 3.55), dpi=100)
        ax.plot(steps_a, vals_a, color=col_a, lw=2, ls="--", label="before PPO")
        ax.plot(steps_b, vals_b, color=col_b, lw=2.5, label="after PPO")
        ax.set_xlim(0, max(xmax, 1))
        ax.set_ylim(*ylim)
        ax.set_xlabel("environment step")
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        buf = BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf).convert("RGB").resize((584, 355), Image.Resampling.LANCZOS)
