"""Unit tests for NavikVlmLossNode and WorldModelPsnrMetric."""

from __future__ import annotations

import math

import pytest
import torch

from Navik_VLA.core.interfaces.metric import Metric
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import LOSSES, METRICS
from Navik_VLA.losses.composite.navik_vlm_loss_node import NavikVlmLossNode
from Navik_VLA.metrics.quality.world_model_psnr_metric import WorldModelPsnrMetric


class TestNavikVlmLossNode:
    """Tests for the composite NavikVLM loss node."""

    def test_registry_and_ports(self) -> None:
        assert "navik_vlm_loss" in LOSSES
        assert LOSSES.get("navik_vlm_loss") is NavikVlmLossNode

        node = NavikVlmLossNode()
        assert len(node.input_ports) > 0
        assert len(node.output_ports) > 0
        assert all(isinstance(port, PortSpec) for port in node.input_ports)
        assert all(isinstance(port, PortSpec) for port in node.output_ports)

        input_names = {port.name for port in node.input_ports}
        assert {
            "logits",
            "action_hiddens",
            "visual_context_emb",
            "world_video_query_hiddens",
            "labels",
        }.issubset(input_names)

        output_names = {port.name for port in node.output_ports}
        assert "output" in output_names

    def test_forward_without_labels_returns_finite_scalar(self) -> None:
        torch.manual_seed(0)
        node = NavikVlmLossNode()
        logits = torch.randn(2, 6, 16)
        action_hiddens = torch.randn(2, 4, 8)
        visual_context_emb = torch.randn(2, 4, 8)
        world_video_query_hiddens = torch.randn(2, 2, 8)

        loss_only_logits = node(logits=logits)
        assert loss_only_logits.shape == ()
        assert torch.isfinite(loss_only_logits)

        loss_all = node(
            logits=logits,
            action_hiddens=action_hiddens,
            visual_context_emb=visual_context_emb,
            world_video_query_hiddens=world_video_query_hiddens,
            labels=None,
        )
        assert loss_all.shape == ()
        assert torch.isfinite(loss_all)

    def test_forward_with_labels_and_ignore_index(self) -> None:
        torch.manual_seed(1)
        ignore_index = -100
        node = NavikVlmLossNode(ignore_index=ignore_index)

        logits_a = torch.randn(2, 5, 12)
        logits_b = logits_a.clone()
        labels = torch.tensor(
            [
                [1, 3, ignore_index, 5, ignore_index],
                [0, ignore_index, 2, 4, 6],
            ],
            dtype=torch.int64,
        )
        # Perturb logits only at ignored positions; loss must be identical.
        logits_b[0, 2] += 10.0
        logits_b[0, 4] -= 7.0
        logits_b[1, 1] += 5.0

        loss_a = node(logits=logits_a, labels=labels)
        loss_b = node(logits=logits_b, labels=labels)
        assert loss_a.shape == ()
        assert torch.isfinite(loss_a)
        assert torch.allclose(loss_a, loss_b, atol=1e-6)

    def test_gradients_propagate_to_all_active_inputs(self) -> None:
        torch.manual_seed(2)
        node = NavikVlmLossNode(
            logits_weight=1.0,
            action_reg_weight=0.2,
            visual_reg_weight=0.3,
            world_query_reg_weight=0.4,
        )
        logits = torch.randn(2, 5, 10, requires_grad=True)
        action_hiddens = torch.randn(2, 3, 8, requires_grad=True)
        visual_context_emb = torch.randn(2, 4, 8, requires_grad=True)
        world_video_query_hiddens = torch.randn(2, 2, 8, requires_grad=True)
        labels = torch.tensor([[1, 2, -100, 4, 5], [0, 3, 2, -100, 1]], dtype=torch.int64)

        loss = node(
            logits=logits,
            action_hiddens=action_hiddens,
            visual_context_emb=visual_context_emb,
            world_video_query_hiddens=world_video_query_hiddens,
            labels=labels,
        )
        loss.backward()

        for tensor in (logits, action_hiddens, visual_context_emb, world_video_query_hiddens):
            assert tensor.grad is not None
            assert torch.isfinite(tensor.grad).all()
            assert tensor.grad.abs().sum().item() > 0.0


class TestWorldModelPsnrMetric:
    """Tests for the world-model PSNR metric."""

    def test_registry_inheritance_and_ports(self) -> None:
        assert "world_model_psnr" in METRICS
        assert METRICS.get("world_model_psnr") is WorldModelPsnrMetric
        assert issubclass(WorldModelPsnrMetric, Metric)

        metric = WorldModelPsnrMetric()
        assert len(metric.input_ports) > 0
        assert len(metric.output_ports) > 0
        assert all(isinstance(port, PortSpec) for port in metric.input_ports)
        assert all(isinstance(port, PortSpec) for port in metric.output_ports)

        assert {port.name for port in metric.input_ports} == {"prediction", "target"}
        assert {port.name for port in metric.output_ports} == {"psnr"}

    def test_exact_psnr_value_on_known_tensors(self) -> None:
        max_val = 1.0
        eps = 1e-8
        metric = WorldModelPsnrMetric(max_val=max_val, eps=eps)

        prediction = torch.zeros(2, 3, 4, 4, dtype=torch.float32)
        target = torch.full((2, 3, 4, 4), 0.1, dtype=torch.float32)
        metric.update(prediction=prediction, target=target)

        expected_mse = 0.01
        expected_psnr = 10.0 * math.log10((max_val**2) / (expected_mse + eps))
        result = metric.compute()

        assert "psnr" in result
        assert math.isfinite(result["psnr"])
        assert result["psnr"] == pytest.approx(expected_psnr, rel=1e-5, abs=1e-5)

    def test_high_psnr_for_identical_tensors(self) -> None:
        max_val = 1.0
        eps = 1e-8
        metric = WorldModelPsnrMetric(max_val=max_val, eps=eps)

        tensor = torch.linspace(0.0, 1.0, steps=24).reshape(2, 3, 2, 2)
        metric.update(prediction=tensor, target=tensor.clone())

        expected_psnr = 10.0 * math.log10((max_val**2) / eps)
        result = metric.compute()
        assert result["psnr"] == pytest.approx(expected_psnr, rel=1e-5, abs=1e-5)
        assert result["psnr"] >= 70.0

    def test_weighted_accumulation_and_reset(self) -> None:
        max_val = 1.0
        eps = 1e-8
        metric = WorldModelPsnrMetric(max_val=max_val, eps=eps)

        # Batch 1: 4 elements, squared error = 0.01 each.
        pred1 = torch.zeros(4, dtype=torch.float32)
        tgt1 = torch.full((4,), 0.1, dtype=torch.float32)
        # Batch 2: 12 elements, squared error = 0.04 each.
        pred2 = torch.zeros(12, dtype=torch.float32)
        tgt2 = torch.full((12,), 0.2, dtype=torch.float32)

        metric.update(prediction=pred1, target=tgt1)
        metric.update(prediction=pred2, target=tgt2)

        weighted_mse = (4 * 0.01 + 12 * 0.04) / 16.0
        expected_psnr = 10.0 * math.log10((max_val**2) / (weighted_mse + eps))
        assert metric.compute()["psnr"] == pytest.approx(expected_psnr, rel=1e-5, abs=1e-5)

        # After reset, only the new batch should be reflected.
        metric.reset()
        metric.update(prediction=pred1, target=tgt1)
        expected_after_reset = 10.0 * math.log10((max_val**2) / (0.01 + eps))
        assert metric.compute()["psnr"] == pytest.approx(expected_after_reset, rel=1e-5, abs=1e-5)
