"""Unit tests for clean startup logging, LFM3 FutureWarning suppression, and once-per-run warnings."""

from __future__ import annotations

import os
import warnings

from loguru import logger

import Halo_VLA
from Halo_VLA.config.overrides import format_model_overrides_summary
from Halo_VLA.training.model_factory import ModelFactory
from Halo_VLA.training.train_arg_parser import parse_args


def test_halo_vla_default_log_level_hides_registry_debug_spam() -> None:
    prev = os.environ.pop("HALE_LOG_LEVEL", None)
    try:
        Halo_VLA.configure_runtime_logging()
        captured: list[str] = []
        sink_id = logger.add(lambda msg: captured.append(str(msg)), level=os.environ.get("HALE_LOG_LEVEL", "INFO"))
        try:
            logger.debug("registered dataset llava_onevision")
            logger.info("visible info message")
        finally:
            logger.remove(sink_id)
        assert not any("llava_onevision" in line for line in captured)
        assert any("visible info message" in line for line in captured)
    finally:
        if prev is not None:
            os.environ["HALE_LOG_LEVEL"] = prev
        Halo_VLA.configure_runtime_logging()


def test_lfm3_past_key_values_future_warning_filtered() -> None:
    Halo_VLA.configure_runtime_logging()
    with warnings.catch_warnings(record=True) as caught:
        warnings.warn(
            "`past_key_values` is deprecated and will be removed in version 5.40.0 for `create_causal_mask`.",
            FutureWarning,
            stacklevel=1,
        )
        warnings.warn(
            "`past_key_values`/`cache_params` are deprecated. Use `cache` instead.",
            FutureWarning,
            stacklevel=1,
        )
    assert len(caught) == 0


def test_model_factory_logs_grouped_summary_instead_of_raw_dict() -> None:
    args = parse_args(["--config", "configs/master/pretrain.yaml"])
    messages: list[str] = []
    sink_id = logger.add(lambda msg: messages.append(str(msg)), level="INFO")
    try:
        cfg = ModelFactory(args).config()
    finally:
        logger.remove(sink_id)

    summary_lines = [m for m in messages if "Model Overrides" in m]
    assert summary_lines, f"expected grouped Model Overrides summary in logs, got {messages}"
    assert "HaloVLMConfig overrides: {" not in "\n".join(messages)
    formatted = format_model_overrides_summary(args.model_overrides)
    assert "Action / Flow" in formatted
    assert cfg.flow_hidden_dim == args.model_overrides["flow_hidden_dim"]
