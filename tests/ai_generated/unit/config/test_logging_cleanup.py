"""Unit tests for clean startup logging, LFM3 FutureWarning suppression, and once-per-run warnings."""

from __future__ import annotations

import logging
import os
import warnings

import pytest
from loguru import logger

import Navik_VLA
from Navik_VLA.core.config.overrides import format_model_overrides_summary
from Navik_VLA.training.model_factory import ModelFactory
from Navik_VLA.training.train_arg_parser import parse_args


def test_navik_vla_default_log_level_hides_registry_debug_spam() -> None:
    prev = os.environ.pop("HALE_LOG_LEVEL", None)
    try:
        Navik_VLA.configure_runtime_logging()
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
        Navik_VLA.configure_runtime_logging()


def test_lfm3_past_key_values_future_warning_filtered() -> None:
    Navik_VLA.configure_runtime_logging()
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


def test_optional_linear_attention_fallback_warnings_filtered_off_cuda() -> None:
    import torch

    if torch.cuda.is_available():
        pytest.skip("fallback advisories are intentionally kept on CUDA machines")

    Navik_VLA.configure_runtime_logging()
    kernel_logger = logging.getLogger("transformers.integrations.hub_kernels")
    kernel_logger.setLevel(logging.WARNING)
    records: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    handler = _Capture()
    kernel_logger.addHandler(handler)
    try:
        kernel_logger.warning(
            "`causal_conv1d_fn` is falling back to its reference PyTorch implementation because "
            "`causal-conv1d` is not installed. This is correct but much slower; install "
            "`causal-conv1d` for the optimized kernel."
        )
        kernel_logger.warning(
            "`chunk_gated_delta_rule` is falling back to its reference PyTorch implementation "
            "because `flash-linear-attention` is not installed. This is correct but much slower; "
            "install `flash-linear-attention` for the optimized kernel."
        )
        kernel_logger.warning("unrelated transformers warning")
    finally:
        kernel_logger.removeHandler(handler)

    assert records == ["unrelated transformers warning"]


def test_training_logger_logs_loss_tensors_without_autograd_warning() -> None:
    from types import SimpleNamespace

    import torch

    from Navik_VLA.training.training_logger import TrainingLogger

    args = SimpleNamespace(log_every=1, tb_image_every=0, tensorboard_dir="", tb_run_name="")
    records = TrainingLogger(args, is_main=True)
    loss = torch.tensor(1.25, requires_grad=True)
    parts = {
        name: loss
        for name in ("loss_rgb_flow_mse", "loss_rgb_edge", "loss_rgb_ssim", "loss_rgb_temporal")
    }
    out = SimpleNamespace(
        lang=loss,
        act=loss,
        vis=loss,
        total=loss,
        vis_sub={**parts, "loss_depth_action": loss, "depth_action_weight": loss},
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        records.step(1, 0, 1, 0, out, 1e-4, torch.zeros(1, 3, 2, 2))


def test_model_factory_logs_grouped_summary_instead_of_raw_dict(tmp_path) -> None:
    import yaml

    cfg_path = tmp_path / "pretrain.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "action": {
                        "navik_flow": {
                            "hidden_dim": 256,
                        }
                    }
                }
            }
        )
    )
    args = parse_args(["--config", str(cfg_path)])
    messages: list[str] = []
    sink_id = logger.add(lambda msg: messages.append(str(msg)), level="INFO")
    try:
        cfg = ModelFactory(args).config()
    finally:
        logger.remove(sink_id)

    summary_lines = [m for m in messages if "Model Overrides" in m]
    assert summary_lines, f"expected grouped Model Overrides summary in logs, got {messages}"
    assert "NavikVLMConfig overrides: {" not in "\n".join(messages)
    formatted = format_model_overrides_summary(args.model_overrides)
    assert "Action / Flow" in formatted
    assert cfg.flow_hidden_dim == args.model_overrides["flow_hidden_dim"]
