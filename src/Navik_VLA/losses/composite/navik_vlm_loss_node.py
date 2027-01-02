"""Composite loss node for NavikVLM outputs in Section 9.3 training graphs."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from Navik_VLA.core.errors import ConfigSchemaError
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import LOSSES


@LOSSES.register_module(name="navik_vlm_loss")
class NavikVlmLossNode(nn.Module):
    """Combines language-modeling logits loss with optional hidden-state regularizers."""

    input_ports = (
        PortSpec("logits", ("B", "S", "V"), "floating"),
        PortSpec("action_hiddens", ("B", "N_act", "D"), "floating", optional=True),
        PortSpec("visual_context_emb", ("B", "N_vis", "D"), "floating", optional=True),
        PortSpec("world_video_query_hiddens", ("B", "N_wv", "D"), "floating", optional=True),
        PortSpec("labels", ("B", "S"), "int64", optional=True),
    )
    output_ports = (PortSpec("output", (), "floating"),)

    def __init__(
        self,
        logits_weight: float = 1.0,
        action_reg_weight: float = 0.1,
        visual_reg_weight: float = 0.1,
        world_query_reg_weight: float = 0.1,
        ignore_index: int = -100,
    ) -> None:
        """Configure loss weights and cross-entropy ``ignore_index`` for NavikVLM outputs."""
        super().__init__()
        for name, value in (
            ("logits_weight", logits_weight),
            ("action_reg_weight", action_reg_weight),
            ("visual_reg_weight", visual_reg_weight),
            ("world_query_reg_weight", world_query_reg_weight),
        ):
            if value < 0.0:
                raise ConfigSchemaError(f"NavikVlmLossNode {name} must be non-negative, got {value}.")
        self.logits_weight = float(logits_weight)
        self.action_reg_weight = float(action_reg_weight)
        self.visual_reg_weight = float(visual_reg_weight)
        self.world_query_reg_weight = float(world_query_reg_weight)
        self.ignore_index = int(ignore_index)

    def forward(
        self,
        logits: torch.Tensor,
        action_hiddens: torch.Tensor | None = None,
        visual_context_emb: torch.Tensor | None = None,
        world_video_query_hiddens: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute scalar weighted NavikVLM loss from ``logits`` and optional auxiliary states."""
        if labels is not None:
            flat_logits = logits.reshape(-1, logits.shape[-1])  # [B*S, V]
            flat_labels = labels.reshape(-1)  # [B*S]
            base_loss = F.cross_entropy(flat_logits, flat_labels, ignore_index=self.ignore_index)  # []
        else:
            base_loss = logits.pow(2).mean()  # []
        total = base_loss * self.logits_weight  # []

        if action_hiddens is not None:
            action_reg = action_hiddens.pow(2).mean() * self.action_reg_weight  # []
            total = total + action_reg  # []
        if visual_context_emb is not None:
            visual_reg = visual_context_emb.pow(2).mean() * self.visual_reg_weight  # []
            total = total + visual_reg  # []
        if world_video_query_hiddens is not None:
            world_reg = world_video_query_hiddens.pow(2).mean() * self.world_query_reg_weight  # []
            total = total + world_reg  # []
        return total  # []
