"""Discrete RT-2 action token settings (used when ``model.action.choice`` is ``rt2_tokens`` or ``both``)."""

from __future__ import annotations

from pydantic import Field

from Navik_VLA.core.config.sections.base import VLASection


class ActionTokensConfig(VLASection):
    """Discrete quantile tokenization parameters for action sequences."""

    ARGS = {
        "token_bins": "action_token_bins",
        "token_steps": "action_token_steps",
    }

    #: quantile bins per action dimension (<act_0>..<act_{bins-1}>)
    token_bins: int = Field(64, ge=2)
    #: future steps encoded as discrete tokens (null = model.action.chunk_size)
    token_steps: int | None = Field(None, ge=1)
