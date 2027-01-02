"""Smoke test of the whole run: YAML config -> training -> evaluation -> saved result."""

import json
from pathlib import Path

from Navik_VLA.cli.vita_toy import load_config, main, parse_args

CONFIGS = Path(__file__).resolve().parents[3] / "configs" / "vita"


def test_the_no_fla_config_inherits_and_only_drops_fla():
    base = load_config(parse_args(["--config", str(CONFIGS / "toy.yaml")]))
    without = load_config(parse_args(["--config", str(CONFIGS / "toy_no_fla.yaml")]))
    assert base.train.fla_weight == 0.25 and without.train.fla_weight == 0.0
    assert without.model == base.model and without.train.steps == base.train.steps


def test_the_two_step_config_only_changes_the_rollout_steps():
    two = load_config(parse_args(["--config", str(CONFIGS / "toy_k2.yaml")]))
    assert two.train.rollout_steps == 2 and two.train.fla_weight == 0.25


def test_a_short_run_learns_and_writes_its_results(tmp_path):
    report = main(
        ["--config", str(CONFIGS / "toy.yaml"), "--steps", "120", "--output_dir", str(tmp_path)]
    )
    saved = json.loads((tmp_path / "toy_with_fla" / "result.json").read_text())
    assert saved["report"] == report and (tmp_path / "toy_with_fla" / "policy.pt").is_file()
    assert report["l1_k1"] < 0.6  # an untrained model is above 0.6 on this task
