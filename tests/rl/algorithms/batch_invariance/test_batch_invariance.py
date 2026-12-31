"""Tests for BatchInvarianceConfig, BatchInvariantRMSNorm, BatchInvariantLinear, and BatchInvarianceVerifier."""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError
from torch import nn

from Halo_VLA.rl.algorithms.batch_invariance.batch_invariance_config import (
    BatchInvarianceConfig,
)
from Halo_VLA.rl.algorithms.batch_invariance.batch_invariance_verifier import (
    BatchInvarianceVerifier,
)
from Halo_VLA.rl.algorithms.batch_invariance.batch_invariant_linear import (
    BatchInvariantLinear,
)
from Halo_VLA.rl.algorithms.batch_invariance.batch_invariant_rms_norm import (
    BatchInvariantRMSNorm,
)
from Halo_VLA.rl.registry import ALGORITHMS


def test_batch_invariance_config_defaults_and_validation() -> None:
    """BatchInvarianceConfig validates defaults and rejects invalid batch size lists."""
    cfg = BatchInvarianceConfig()
    assert cfg.tile_size == 32
    assert cfg.eps == 1e-6
    assert cfg.atol == 0.0
    assert cfg.test_batch_sizes == [1, 2, 4, 8, 16]

    with pytest.raises(ValidationError):
        BatchInvarianceConfig(test_batch_sizes=[])

    with pytest.raises(ValidationError):
        BatchInvarianceConfig(test_batch_sizes=[1, 0, 4])

    with pytest.raises(ValidationError):
        BatchInvarianceConfig(tile_size=0)


def test_batch_invariant_rms_norm_exact_invariance() -> None:
    """BatchInvariantRMSNorm produces exact max_abs_diff == 0.0 across batch sizes [1, 2, 4, 8]."""
    torch.manual_seed(0)
    dim = 40
    norm = BatchInvariantRMSNorm(dim=dim, eps=1e-6, tile_size=16)
    x_ref = torch.randn(1, dim)

    verifier = BatchInvarianceVerifier(BatchInvarianceConfig(test_batch_sizes=[1, 2, 4, 8]))
    report = verifier.verify(norm, x_ref, seed=7)

    assert report["max_abs_diff"] == 0.0
    assert report["is_bitwise_invariant"] is True
    assert report["argmax_flip_rate"] == 0.0


def test_batch_invariant_linear_from_linear_parity_and_exact_invariance() -> None:
    """BatchInvariantLinear matches nn.Linear and is bitwise invariant across batch sizes."""
    torch.manual_seed(1)
    in_features, out_features = 40, 12
    ref_linear = nn.Linear(in_features, out_features, bias=True)
    inv_linear = BatchInvariantLinear.from_linear(ref_linear, tile_size=16)

    x = torch.randn(4, in_features)
    with torch.no_grad():
        y_ref = ref_linear(x)
        y_inv = inv_linear(x)

    assert y_inv.shape == y_ref.shape
    assert torch.allclose(y_inv, y_ref, atol=1e-5)

    x_single = torch.randn(1, in_features)
    verifier = BatchInvarianceVerifier(BatchInvarianceConfig(test_batch_sizes=[1, 2, 4, 8]))
    report = verifier.verify(inv_linear, x_single, seed=11)

    assert report["max_abs_diff"] == 0.0
    assert report["is_bitwise_invariant"] is True
    assert report["argmax_flip_rate"] == 0.0


def test_batch_invariance_verifier_registered_and_report_structure() -> None:
    """BatchInvarianceVerifier is registered under 'batch_invariance' in ALGORITHMS."""
    assert "batch_invariance" in ALGORITHMS
    assert ALGORITHMS.get("batch_invariance") is BatchInvarianceVerifier

    torch.manual_seed(2)
    block = nn.Sequential(
        BatchInvariantRMSNorm(dim=24, tile_size=8),
        BatchInvariantLinear(in_features=24, out_features=10, tile_size=8),
    )
    cfg = BatchInvarianceConfig(test_batch_sizes=[1, 2, 4, 8])
    verifier = BatchInvarianceVerifier(cfg)
    report = verifier.verify(block, torch.randn(1, 24), seed=3)

    assert report["max_abs_diff"] == 0.0
    assert report["mean_abs_diff"] == 0.0
    assert report["is_bitwise_invariant"] is True
    assert report["argmax_flip_rate"] == 0.0
    assert "per_batch_size" in report
    assert len(report["per_batch_size"]) == 4
