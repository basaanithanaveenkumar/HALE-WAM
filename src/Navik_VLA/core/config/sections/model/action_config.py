"""``model.action``: single choice of action decoder (``navik_flow``, ``rt2_tokens``, or ``both``)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from Navik_VLA.core.config.sections.base import VLASection

from .action_tokens_config import ActionTokensConfig
from .flow_config import FlowConfig

_DECODING_MAP: dict[str, str] = {
    "navik_flow": "flow",
    "rt2_tokens": "tokens",
    "both": "both",
}


class ActionConfig(VLASection):
    """Action / proprioception spaces and active action head parameters."""

    ARGS = {
        "action_dim": "action_dim",
        "state_dim": "state_dim",
        "chunk_size": "action_chunk_size",
    }
    OVERRIDES = {
        "state_hidden_dims": "state_hidden_dims",
        "state_dropout": "state_dropout",
        "num_action_query_tokens": "num_action_query_tokens",
    }

    #: action decoder: navik_flow (continuous Flow Matching) | rt2_tokens (discrete) | both
    choice: Literal["navik_flow", "rt2_tokens", "both"] = "navik_flow"
    #: robot action vector dim (e.g. 14 ALOHA, 29 G1, 7 LIBERO/DROID)
    action_dim: int = Field(32, gt=0)
    #: proprioceptive state vector dim
    state_dim: int = Field(32, gt=0)
    #: future action steps predicted per chunk
    chunk_size: int = Field(16, gt=0)
    #: number of <halo_action> query tokens extracted per action chunk
    num_action_query_tokens: int = Field(1, ge=1)
    #: proprioceptive state encoder MLP dims and dropout
    state_hidden_dims: list[int] = Field(default_factory=lambda: [256, 512])
    state_dropout: float = Field(0.1, ge=0.0, lt=1.0)
    #: Flow Matching action head settings (when choice=navik_flow or both)
    navik_flow: FlowConfig = Field(default_factory=FlowConfig)
    #: RT-2 quantile token settings (when choice=rt2_tokens or both)
    rt2_tokens: ActionTokensConfig = Field(default_factory=ActionTokensConfig)

    @model_validator(mode="after")
    def _validate_choice(self) -> ActionConfig:
        shared = {"action_dim", "state_dim", "chunk_size", "num_action_query_tokens", "state_hidden_dims", "state_dropout"}
        allowed_by_choice = {
            "navik_flow": shared | {"navik_flow"},
            "rt2_tokens": shared | {"rt2_tokens"},
            "both": shared | {"navik_flow", "rt2_tokens"},
        }
        self._require_allowed_fields("model.action", self.choice, allowed_by_choice[self.choice])
        return self

    def train_arguments(self) -> dict[str, Any]:
        out = super().train_arguments()
        if "choice" in self.model_fields_set:
            out["action_decoding"] = _DECODING_MAP[self.choice]
        return out
