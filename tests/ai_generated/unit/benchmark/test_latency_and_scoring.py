"""Timing and scoring helpers of the DROID comparison."""

import pytest
import torch

from Navik_VLA.evaluation.benchmark import EpisodeFeatures, EpisodeScorer, LatencyMeter
from Navik_VLA.core.exceptions import EvaluationError


def test_operations_are_interleaved_and_warmup_is_not_counted():
    calls = []
    meter = LatencyMeter(torch.device("cpu"), repeats=3, warmup=1)
    stats = meter.measure({"a": lambda: calls.append("a"), "b": lambda: calls.append("b")})
    assert calls == ["a", "b"] * 4
    assert stats["a"].repeats == 3 and 0 <= stats["a"].min_ms <= stats["a"].median_ms


def test_a_measurement_needs_a_repeat():
    with pytest.raises(EvaluationError):
        LatencyMeter(torch.device("cpu"), repeats=0)


def test_action_errors_ignore_padded_steps():
    actions = torch.zeros(1, 3, 2)
    actions[:, 2] = 50.0
    batch = {"actions": actions, "action_mask": torch.tensor([[1, 1, 0]])}
    squared, absolute, count = EpisodeScorer.action_errors(torch.ones(1, 3, 2), batch)
    assert (squared, absolute, count) == (4.0, 4.0, 4)


def test_selecting_rows_keeps_every_field():
    features = EpisodeFeatures(*(torch.arange(4).view(4, 1) for _ in range(7)))
    picked = features.select(torch.tensor([2, 0]))
    assert len(features) == 4 and all(v.flatten().tolist() == [2, 0] for v in picked.values())
