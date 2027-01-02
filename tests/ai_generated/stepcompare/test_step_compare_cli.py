"""The command line: argument checks, and a real checkpoint when one is available."""

from pathlib import Path

import pytest

from Navik_VLA.cli.step_compare import main, parse_steps
from Navik_VLA.core.exceptions import NavikVLAConfigError

ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT = ROOT / "outputs/experiments/droid_with_mot/navik_vla_epoch250.pt"
DATA = ROOT / "outputs/data/droid_one_episode"


def test_parse_steps_sorts_and_dedupes():
    assert parse_steps("8, 1,2,2", 64) == (1, 2, 8)


@pytest.mark.parametrize("text", ["", "a,b", "0,2", "1,64", "1,100"])
def test_parse_steps_rejects_bad_lists(text):
    with pytest.raises(NavikVLAConfigError):
        parse_steps(text, 64)


@pytest.mark.skipif(not (CHECKPOINT.is_file() and DATA.is_dir()), reason="needs the DROID checkpoint and data in outputs/")
def test_real_checkpoint_writes_every_file(tmp_path):
    output = tmp_path / "compare"
    main(["--checkpoint", str(CHECKPOINT), "--droid_data_root", str(DATA), "--moments", "1", "--steps", "1,2",
          "--reference_steps", "4", "--output", str(output)])
    for suffix in ("_1.png", ".gif", ".mp4"):
        assert Path(f"{output}{suffix}").stat().st_size > 0
