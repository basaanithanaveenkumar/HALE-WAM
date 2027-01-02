"""PSNR and the "how many steps does flow matching need" lookup."""

import numpy as np

from Navik_VLA.visualization.stepcompare.image_metrics import ImageMetrics
from Navik_VLA.visualization.stepcompare.step_sweep import StepSweep


def test_psnr_of_known_error():
    a = np.zeros((4, 4, 3), np.uint8)
    b = np.full((4, 4, 3), 255 * 0.1, np.uint8) + 1  # mse close to (0.1 * 255)^2
    assert 19.5 < ImageMetrics.psnr(a, b) < 20.5
    assert ImageMetrics.psnr(a, a) == ImageMetrics.MAX_DB


def make(flow, mean):
    blank = np.zeros((2, 2, 3), np.uint8)
    return StepSweep("task", (1, 2, 4, 8), blank, blank, blank, 64, [blank] * 4, [blank] * 4, flow, mean)


def test_matching_steps():
    sweep = make(flow=[10.0, 14.0, 20.0, 30.0], mean=[21.0, 25.0, 31.0, 31.0])
    assert sweep.matching_steps(0) == 8     # MeanFlow's 1 step (21 dB) is first matched by flow matching at 8
    assert sweep.matching_steps(2) is None  # 31 dB is never reached by flow matching
    assert make(flow=[30.0] * 4, mean=[20.0] * 4).matching_steps(0) == 1


def scene(flow, mean):
    from Navik_VLA.visualization.stepcompare.sweep_scene import SweepScene
    return SweepScene(make(flow, mean), "note")


def test_headline_says_what_the_numbers_say():
    assert "needs 8 steps" in scene([10.0, 14.0, 20.0, 30.0], [21.0, 25.0, 31.0, 31.0])._headline()
    assert "already that close at 1 step." in scene([30.0] * 4, [20.0] * 4)._headline()
    assert "does not get there within 8 steps" in scene([10.0] * 4, [20.0] * 4)._headline()


def test_scene_draws_every_stage():
    stages = list(scene([10.0, 14.0, 20.0, 30.0], [21.0, 25.0, 31.0, 31.0]).frames())
    assert len(stages) == 6  # empty grid, four columns, final hold
    assert all(canvas.image().size == (1840, 1040) for canvas, _ in stages)
