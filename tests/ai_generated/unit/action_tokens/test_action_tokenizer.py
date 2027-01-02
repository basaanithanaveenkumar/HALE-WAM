import json

import numpy as np
import pytest

from Navik_VLA.data.action_tokens import ActionTokenizer, RoundTripReport
from Navik_VLA.core.exceptions import NavikVLAConfigError


def test_round_trip_is_within_half_a_bin_inside_the_bounds():
    rng = np.random.default_rng(0)
    actions = rng.uniform([-1, 0, 5], [1, 0.04, 9], (1000, 3))
    tokenizer = ActionTokenizer(np.array([-1, 0, 5]), np.array([1, 0.04, 9]), bins=256)
    tokens = tokenizer.encode(actions)
    assert tokens.dtype == np.int64 and tokens.min() >= 0 and tokens.max() <= 255
    error = np.abs(tokenizer.decode(tokens) - actions)
    assert np.all(error <= tokenizer.bin_width / 2 + 1e-6)


def test_edges_outliers_and_constant_values():
    tokenizer = ActionTokenizer(np.array([0.0, 2.0]), np.array([1.0, 2.0]), bins=4)
    tokens = tokenizer.encode(np.array([[0.0, 2.0], [1.0, 2.0], [-5.0, 9.0], [0.26, 2.0]]))
    assert tokens[:, 0].tolist() == [0, 3, 0, 1]  # top edge joins the last bin; outliers clip
    assert tokens[:, 1].tolist() == [0, 0, 3, 0]  # a joint that never moves still encodes
    np.testing.assert_allclose(tokenizer.decode(np.array([[0, 0], [3, 0]]))[:, 0], [0.125, 0.875])


def test_fit_uses_quantiles_and_save_load_round_trips(tmp_path):
    actions = np.concatenate([np.linspace(0, 1, 998), [-100, 100]])[:, None]
    tokenizer = ActionTokenizer.fit(actions, bins=16, low_quantile=0.01, high_quantile=0.99)
    assert -0.1 < tokenizer.low[0] < 0.1 and 0.9 < tokenizer.high[0] < 1.1  # outliers ignored
    tokenizer.save(tmp_path / "t.json")
    assert json.loads((tmp_path / "t.json").read_text())["scheme"] == "uniform"
    loaded = ActionTokenizer.load(tmp_path / "t.json")
    np.testing.assert_array_equal(loaded.encode(actions), tokenizer.encode(actions))


def test_bad_input_is_rejected():
    tokenizer = ActionTokenizer(np.zeros(2), np.ones(2))
    with pytest.raises(ValueError):
        tokenizer.encode(np.zeros((3, 5)))
    with pytest.raises(ValueError):
        tokenizer.decode(np.array([[0, 256]]))
    with pytest.raises(NavikVLAConfigError):
        ActionTokenizer.load("missing.json")
    with pytest.raises(NavikVLAConfigError):
        ActionTokenizer.fit(np.zeros((0, 2)))


def test_report_separates_clipping_from_binning_error():
    tokenizer = ActionTokenizer(np.zeros(1), np.ones(1), bins=10)
    report = RoundTripReport.measure(tokenizer, np.array([[0.51], [3.0]]), ["x"], 1)
    assert report.max_error_in_range[0] <= 0.05 + 1e-6
    assert report.max_error[0] == pytest.approx(3.0 - 0.95, rel=1e-5)
    assert report.clipped_fraction[0] == 0.5 and "| x |" in report.table()
