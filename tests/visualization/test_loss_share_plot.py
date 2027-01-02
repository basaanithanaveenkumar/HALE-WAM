"""Tests for LossSharePlot log parsing and rendering.

Covers Spec B requirement 4:
- Multi-epoch ``train.log`` lines (``Epoch 1 | Step 10/68 ...``, ``Epoch 2 | Step 10/68 ...``)
  produce strictly increasing monotonic ``step`` coordinates (``[10.0, 78.0]``) and attach
  following ``world_model:`` values.
- Legacy lines without ``Epoch`` prefix roll over strictly when ``Step`` decreases (``<``),
  NOT on duplicate equal step numbers.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from Navik_VLA.visualization.loss_share_plot import LossSharePlot


def _fmt_main_line(
    *,
    epoch: int | None,
    step: int,
    total_steps: int,
    lang: float = 0.1,
    act: float = 0.2,
    vis: float = 0.3,
    flow_mse: float = 0.15,
    perc: float = 0.05,
    ssim: float = 0.06,
    temp: float = 0.04,
    total: float = 0.6,
) -> str:
    prefix = f"Epoch {epoch} | " if epoch is not None else ""
    return (
        f"2026-12-23 12:00:00 | INFO | {prefix}Step {step}/{total_steps} | "
        f"lang={lang} act={act} vis={vis} "
        f"(flow_mse={flow_mse} perc={perc} ssim={ssim} temp={temp}) total={total}"
    )


def test_multiepoch_lines_produce_monotonic_steps_and_attach_world_model(tmp_path: Path) -> None:
    """Spec B.4: Epoch 1 Step 10/68 and Epoch 2 Step 10/68 map to [10.0, 78.0] with wm keys."""
    log_path = tmp_path / "train.log"
    log_path.write_text(
        "\n".join(
            [
                _fmt_main_line(epoch=1, step=10, total_steps=68, lang=1.2e-1, total=0.9),
                "2026-12-23 12:00:01 | INFO | world_model: rgb=0.25 dino=1.5e-2 depth=0.4",
                _fmt_main_line(epoch=2, step=10, total_steps=68, lang=5.0e-2, total=0.45),
                "2026-12-23 12:00:02 | INFO | world_model: rgb=0.12 dino=0.008 depth=0.19",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    plotter = LossSharePlot()
    rows = plotter.parse_train_log(log_path)

    assert len(rows) == 2
    assert [row["step"] for row in rows] == pytest.approx([10.0, 78.0])
    assert rows[0]["step"] < rows[1]["step"]

    # First row main scalars + attached world_model values
    assert rows[0]["lang"] == pytest.approx(0.12)
    assert rows[0]["total"] == pytest.approx(0.9)
    assert rows[0]["rgb"] == pytest.approx(0.25)
    assert rows[0]["dino"] == pytest.approx(0.015)
    assert rows[0]["depth"] == pytest.approx(0.4)

    # Second row main scalars + attached world_model values
    assert rows[1]["lang"] == pytest.approx(0.05)
    assert rows[1]["total"] == pytest.approx(0.45)
    assert rows[1]["rgb"] == pytest.approx(0.12)
    assert rows[1]["dino"] == pytest.approx(0.008)
    assert rows[1]["depth"] == pytest.approx(0.19)


def test_legacy_lines_roll_over_only_on_strict_decrease() -> None:
    """Spec B.4: without Epoch prefix, rollover happens strictly on step < prev, not ==."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "train.log"
        log_path.write_text(
            "\n".join(
                [
                    _fmt_main_line(epoch=None, step=10, total_steps=20, total=1.0),
                    # Duplicate equal step must NOT trigger rollover
                    _fmt_main_line(epoch=None, step=10, total_steps=20, total=0.95),
                    _fmt_main_line(epoch=None, step=20, total_steps=20, total=0.8),
                    # Strict decrease (5 < 20) MUST roll over (+20)
                    _fmt_main_line(epoch=None, step=5, total_steps=20, total=0.6),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        plotter = LossSharePlot()
        rows = plotter.parse_train_log(log_path)

    assert [row["step"] for row in rows] == pytest.approx([10.0, 10.0, 20.0, 25.0])


def test_orphan_world_model_line_and_empty_log(tmp_path: Path) -> None:
    """Edge cases: orphan world_model line is ignored; empty log returns [] / None."""
    empty_log = tmp_path / "empty.log"
    empty_log.write_text("unrelated log line\nworld_model: rgb=0.5 dino=0.2 depth=0.1\n", encoding="utf-8")

    plotter = LossSharePlot()
    assert plotter.parse_train_log(empty_log) == []
    assert plotter.render(tmp_path / "out", empty_log) is None


def test_render_creates_non_empty_loss_share_image(tmp_path: Path) -> None:
    """Smoke check: render writes output_dir / filename and returns its Path."""
    log_path = tmp_path / "train.log"
    log_path.write_text(
        "\n".join(
            [
                _fmt_main_line(epoch=1, step=10, total_steps=68, total=1.0),
                "world_model: rgb=0.2 dino=0.1 depth=0.3",
                _fmt_main_line(epoch=2, step=10, total_steps=68, total=0.5),
                "world_model: rgb=0.1 dino=0.05 depth=0.15",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "plots"
    out_dir.mkdir()
    plotter = LossSharePlot()
    result = plotter.render(out_dir, log_path, title="Loss Share Test", filename="loss_share.webp")

    assert result == out_dir / "loss_share.webp"
    assert result.exists()
    assert result.stat().st_size > 0
