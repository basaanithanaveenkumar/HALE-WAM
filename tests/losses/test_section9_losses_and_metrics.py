"""Unit tests for Section 9.3 loss nodes and quality metrics."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from Navik_VLA.core.interfaces.metric import Metric
from Navik_VLA.core.registry import LOSSES, METRICS
from Navik_VLA.losses.composite.weighted_sum_loss import WeightedSumLoss
from Navik_VLA.losses.objectives.cross_entropy_loss_node import CrossEntropyLossNode
from Navik_VLA.losses.objectives.mse_loss_node import MseLossNode
from Navik_VLA.metrics.quality.token_mse_metric import TokenMseMetric


class TestMseLossNode:
    """Tests for MseLossNode (LOSSES['mse'])."""

    def test_registry_matches_functional_and_gradients(self) -> None:
        assert "mse" in LOSSES
        assert LOSSES.get("mse") is MseLossNode

        torch.manual_seed(0)
        pred = torch.randn(2, 4, 8, requires_grad=True)
        target = torch.randn(2, 4, 8)
        node = MseLossNode()

        loss = node(pred, target)
        expected = F.mse_loss(pred, target)
        assert loss.shape == ()
        assert torch.allclose(loss, expected, atol=1e-6)

        loss.backward()
        assert pred.grad is not None and torch.isfinite(pred.grad).all()


class TestCrossEntropyLossNode:
    """Tests for CrossEntropyLossNode (LOSSES['cross_entropy'])."""

    def test_registry_ignore_index_and_gradients(self) -> None:
        assert "cross_entropy" in LOSSES
        assert LOSSES.get("cross_entropy") is CrossEntropyLossNode

        torch.manual_seed(1)
        batch, seq_len, vocab = 2, 5, 11
        logits = torch.randn(batch, seq_len, vocab, requires_grad=True)
        labels = torch.randint(0, vocab, (batch, seq_len), dtype=torch.int64)
        labels[0, -1] = -100

        node = CrossEntropyLossNode(ignore_index=-100)
        loss = node(logits, labels)
        expected = F.cross_entropy(
            logits.reshape(-1, vocab),
            labels.reshape(-1),
            ignore_index=-100,
        )
        assert loss.shape == ()
        assert torch.allclose(loss, expected, atol=1e-6)

        loss.backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()


class TestWeightedSumLoss:
    """Tests for WeightedSumLoss (LOSSES['weighted_sum'])."""

    def test_weighted_sum_exact_value(self) -> None:
        assert "weighted_sum" in LOSSES
        assert LOSSES.get("weighted_sum") is WeightedSumLoss

        node = WeightedSumLoss(weights={"mse": 0.5, "ce": 2.0})
        mse = torch.tensor(4.0, requires_grad=True)
        ce = torch.tensor(1.5, requires_grad=True)

        total = node(mse=mse, ce=ce)
        assert total.shape == ()
        assert torch.allclose(total, torch.tensor(5.0), atol=1e-6)

        total.backward()
        assert mse.grad is not None and torch.allclose(mse.grad, torch.tensor(0.5))
        assert ce.grad is not None and torch.allclose(ce.grad, torch.tensor(2.0))

    def test_missing_or_unexpected_term_raises(self) -> None:
        node = WeightedSumLoss(weights={"mse": 1.0, "ce": 0.5})

        with pytest.raises(Exception) as missing_exc:
            node(mse=torch.tensor(1.0))
        assert type(missing_exc.value).__name__ == "MissingInputError"

        with pytest.raises(Exception) as unexpected_exc:
            node(mse=torch.tensor(1.0), ce=torch.tensor(2.0), extra=torch.tensor(3.0))
        assert type(unexpected_exc.value).__name__ == "UnexpectedInputError"


class TestTokenMseMetric:
    """Tests for TokenMseMetric (METRICS['token_mse'])."""

    def test_registry_weighted_accumulation_and_reset(self) -> None:
        assert "token_mse" in METRICS
        assert METRICS.get("token_mse") is TokenMseMetric

        metric = TokenMseMetric()
        assert isinstance(metric, Metric)

        # Batch 1: 4 elements, squared error = 1.0 each -> sum = 4.0
        pred1 = torch.ones(1, 2, 2)
        target1 = torch.zeros(1, 2, 2)
        # Batch 2: 12 elements, squared error = 4.0 each -> sum = 48.0
        pred2 = torch.full((3, 2, 2), 2.0)
        target2 = torch.zeros(3, 2, 2)

        metric.reset()
        metric.update(pred1, target1)
        metric.update(pred2, target2)
        result = metric.compute()

        # Weighted average over all 16 elements: (4.0 + 48.0) / 16 = 3.25
        assert "mse" in result
        assert pytest.approx(result["mse"], abs=1e-6) == 3.25

        # Reset clears accumulated state
        metric.reset()
        metric.update(pred1, target1)
        after_reset = metric.compute()
        assert pytest.approx(after_reset["mse"], abs=1e-6) == 1.0
