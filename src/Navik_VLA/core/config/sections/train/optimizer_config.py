"""Optimizer selection and hyperparameters under ``train.optimizer``."""

from __future__ import annotations

from typing import Literal

from Navik_VLA.core.config.sections.base import VLASection


class OptimizerConfig(VLASection):
    """Selects the training optimizer and its hyperparameters (Muon by default)."""

    ARGS = {
        "choice": "optimizer",
        "momentum": "muon_momentum",
        "nesterov": "muon_nesterov",
        "ns_steps": "muon_ns_steps",
        "ns_coefficients": "muon_ns_coefficients",
        "eps": "muon_eps",
        "adjust_lr_fn": "muon_adjust_lr_fn",
        "beta1": "adam_beta1",
        "beta2": "adam_beta2",
        "adam_eps": "adam_eps",
        "aux_fused": "muon_aux_fused",
        "aux_foreach": "muon_aux_foreach",
        "grokfast_enabled": "muon_grokfast_enabled",
        "grokfast_alpha": "muon_grokfast_alpha",
        "grokfast_lamb": "muon_grokfast_lamb",
    }

    choice: Literal["muon", "adamw", "adam", "sgd"] = "muon"
    # Muon hyperparameters (used for 2D hidden matrices; momentum/nesterov also used by SGD).
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
    ns_coefficients: tuple[float, float, float] = (3.4445, -4.775, 2.0315)
    eps: float = 1e-7
    adjust_lr_fn: Literal["original", "match_rms_adamw", "spectral_unclamped"] = "match_rms_adamw"
    # Adam / AdamW hyperparameters (also used by Muon's auxiliary AdamW group).
    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    # Low-VRAM controls for auxiliary AdamW (fused on CUDA avoids multi-tensor temp buffers).
    aux_fused: bool = True
    aux_foreach: bool = False
    # Grokfast-EMA slow-gradient amplification (Lee et al., 2024) for sample efficiency.
    grokfast_enabled: bool = False
    grokfast_alpha: float = 0.98
    grokfast_lamb: float = 2.0
