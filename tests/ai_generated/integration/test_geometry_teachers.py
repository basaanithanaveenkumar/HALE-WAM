"""The real DA3 teacher and the teacher benchmark on simulator frames (skipped without them)."""

import os
from pathlib import Path

import numpy as np
import pytest

REPO = Path(os.environ.get("HALE_SIM_ROOT", Path(__file__).parents[3]))
SIM = REPO / "outputs" / "data" / "sim_code" / "code"
MENAGERIE = Path(__file__).parents[3] / "ext_pkgs" / "mujoco_menagerie"
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("depth_anything_3")
pytestmark = pytest.mark.skipif(
    int(mujoco.__version__.split(".")[0]) < 4
    or not SIM.exists()
    or not (MENAGERIE / "aloha").exists(),
    reason="needs MuJoCo 4 first on PYTHONPATH, the generator code and the menagerie submodule",
)


@pytest.fixture(scope="module")
def frames():
    from Navik_VLA.data.generation.benchmark import SimDepthScenes

    return SimDepthScenes(str(SIM), str(MENAGERIE)).frames("aloha", 2, seed=1)


def test_da3_labels_are_metric_sharp_and_consistent(frames):
    from Navik_VLA.data.generation.teachers import DA3Teacher

    labels = DA3Teacher(upscale=2).infer(np.stack([f.rgb for f in frames]))
    assert labels.depth.shape == (2, 224, 224) and labels.normal.shape == (2, 224, 224, 3)
    assert labels.valid.mean() > 0.95 and np.allclose(
        np.linalg.norm(labels.normal, axis=-1), 1, atol=1e-3
    )
    truth = np.median(frames[0].depth)
    assert 0.5 * truth < np.median(labels.depth[0]) < 1.5 * truth  # metres, roughly right
    assert 150 < labels.focal_px[0] < 300  # true focal of the overhead camera: 202 px


def test_teacher_benchmark_command(tmp_path):
    import json

    from Navik_VLA.cli.teacher_benchmark import main

    out = tmp_path / "bench.json"
    main(
        [
            "--robots",
            "aloha",
            "--frames",
            "2",
            "--setups",
            "da3",
            "--sim_dir",
            str(SIM),
            "--menagerie_dir",
            str(MENAGERIE),
            "--output",
            str(out),
        ]
    )
    row = json.loads(out.read_text())["rows"][0]
    assert 0 <= row["depth_boundary_f1"] <= 1 and row["seconds_per_frame"] > 0
