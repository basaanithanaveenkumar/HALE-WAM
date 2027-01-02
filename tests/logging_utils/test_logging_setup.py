"""Unit tests for Navik_VLA.logging_utils from the Wave 1 public API specification."""

import logging as stdlib_logging
import random
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from loguru import logger
from pydantic import ValidationError
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from Navik_VLA.logging_utils.logging_config import LoggingConfig, load_logging_config
from Navik_VLA.logging_utils.logging_setup import configure_logging, log_run_metadata
from Navik_VLA.logging_utils.tensorboard_logger import TensorBoardLogger


@pytest.fixture(autouse=True)
def _isolate_loguru_and_stdlib() -> Iterator[None]:
    """Reset loguru sinks and stdlib root handlers around each test."""
    saved_handlers = stdlib_logging.root.handlers[:]
    saved_level = stdlib_logging.root.level
    logger.remove()
    try:
        yield
    finally:
        logger.remove()
        stdlib_logging.root.handlers = saved_handlers
        stdlib_logging.root.level = saved_level


def _fail_with_local_secret() -> None:
    """Raise a RuntimeError while holding a local secret variable in frame locals."""
    api_secret = "TOP_SECRET_TOKEN_8831"
    if api_secret:
        raise RuntimeError("simulated stage failure")


def test_logging_config_defaults_and_strict_validation() -> None:
    """Spec 4 / Section 9.6 & 9.7: LoggingConfig has required fields, diagnose=False, strict."""
    cfg = LoggingConfig()
    required_fields = (
        "console_level file_level rotation retention enqueue "
        "diagnose log_interval metric_interval image_interval histogram_interval"
    ).split()
    assert all(hasattr(cfg, field_name) for field_name in required_fields)
    assert cfg.diagnose is False
    with pytest.raises(ValidationError):
        LoggingConfig(unknown_logging_option=True)  # type: ignore[call-arg]


def test_load_logging_config_default_custom_and_missing(tmp_path: Path) -> None:
    """Spec 4 / Section 9.7: load_logging_config loads default, YAML, or raises FileNotFoundError."""
    default_cfg = load_logging_config()
    assert isinstance(default_cfg, LoggingConfig) and default_cfg.diagnose is False
    custom_yaml = tmp_path / "custom_logging.yaml"
    custom_yaml.write_text(
        "console_level: WARNING\nfile_level: INFO\nrotation: '10 MB'\nretention: null\n"
        "enqueue: false\ndiagnose: false\nlog_interval: 5\nmetric_interval: 20\n"
        "image_interval: 50\nhistogram_interval: 250\n",
        encoding="utf-8",
    )
    loaded = load_logging_config(custom_yaml)
    assert (loaded.console_level, loaded.file_level, loaded.log_interval) == ("WARNING", "INFO", 5)
    assert loaded.enqueue is False
    with pytest.raises(FileNotFoundError):
        load_logging_config(tmp_path / "missing_logging.yaml")


def test_configure_logging_rank0_fields_and_no_diagnose_leak(tmp_path: Path) -> None:
    """Spec 5 / Section 9.7: rank 0 writes train.log with run/stage/step/rank and diagnose=False."""
    handler_ids = configure_logging(tmp_path, rank=0, run_name="wave1_run", stage="pretrain")
    assert isinstance(handler_ids, list) and len(handler_ids) >= 1
    assert all(isinstance(hid, int) for hid in handler_ids)
    logger.info("epoch started")
    logger.bind(step=42).info("step progress")
    try:
        _fail_with_local_secret()
    except RuntimeError:
        logger.exception("caught failure")
    logger.complete()
    logger.remove()
    log_content = (tmp_path / "train.log").read_text(encoding="utf-8")
    for token in ("wave1_run", "pretrain", "42", "epoch started", "simulated stage failure"):
        assert token in log_content
    assert "TOP_SECRET_TOKEN_8831" not in log_content


def test_configure_logging_nonzero_rank_and_stdlib_intercept(tmp_path: Path) -> None:
    """Spec 5 / Section 9.7: rank>0 writes WARNING+ to train_rank<N>.log; stdlib logs route in."""
    rank_dir = tmp_path / "ddp"
    configure_logging(rank_dir, LoggingConfig(enqueue=False), rank=2, run_name="ddp", stage="train")
    logger.debug("rank2 debug hidden")
    logger.info("rank2 info hidden")
    logger.warning("rank2 warning visible")
    logger.error("rank2 error visible")
    logger.remove()
    assert not (rank_dir / "train.log").exists()
    rank_log = (rank_dir / "train_rank2.log").read_text(encoding="utf-8")
    assert "rank2 debug hidden" not in rank_log and "rank2 info hidden" not in rank_log
    assert "rank2 warning visible" in rank_log and "rank2 error visible" in rank_log

    intercept_dir = tmp_path / "intercept"
    configure_logging(intercept_dir, LoggingConfig(enqueue=False), rank=0)
    stdlib_logging.getLogger("third_party.pkg").warning("stdlib warning intercepted")
    logger.remove()
    assert "stdlib warning intercepted" in (intercept_dir / "train.log").read_text(encoding="utf-8")


def test_log_run_metadata_writes_entries(tmp_path: Path) -> None:
    """Spec 5 / Section 9.7: log_run_metadata records metadata fields to train.log."""
    configure_logging(tmp_path, LoggingConfig(enqueue=False), rank=0, run_name="meta", stage="eval")
    result = log_run_metadata({"git_commit": "abc1234", "seed": 77, "device": "cpu"})
    logger.remove()
    assert result is None
    content = (tmp_path / "train.log").read_text(encoding="utf-8")
    assert all(token in content for token in ("git_commit", "abc1234", "77", "cpu"))


def test_tensorboard_logger_tags_text_hparams_and_rng(tmp_path: Path) -> None:
    """Spec 6 / Section 9.7: rank 0 logs stable tags, text, hparams without altering RNG state."""
    random.seed(314)
    torch.manual_seed(314)
    py_state_before = random.getstate()
    torch_state_before = torch.random.get_rng_state().clone()
    tb_dir = tmp_path / "tb_main"
    with TensorBoardLogger(tb_dir, rank=0) as tb:
        tb.log_loss("flow", 0.5, 10)
        tb.log_metric("success", 0.75, 10)
        tb.log_lr(1e-4, 10)
        tb.log_grad_norm(1.25, 10)
        tb.log_throughput(64.0, 10)
        tb.log_gpu_memory(512.0, 10)
        tb.log_text("recipe/resolved", "seed: 314", 0)
        tb.log_hparams({"lr": 1e-4}, {"final_loss": 0.5})
    assert random.getstate() == py_state_before
    assert torch.equal(torch.random.get_rng_state(), torch_state_before)

    acc = EventAccumulator(str(tb_dir))
    acc.Reload()
    expected_scalars = {
        "train/loss/flow": 0.5,
        "eval/metric/success": 0.75,
        "optim/learning_rate": 1e-4,
        "optim/grad_norm": 1.25,
        "performance/samples_per_second": 64.0,
        "system/gpu_memory": 512.0,
    }
    for tag, expected_val in expected_scalars.items():
        events = acc.Scalars(tag)
        assert len(events) == 1 and events[0].step == 10
        # 1e-6 relative tolerance accounts for float32 SummaryProto serialization.
        assert events[0].value == pytest.approx(expected_val, rel=1e-6)
    raw_bytes = b"".join(path.read_bytes() for path in tb_dir.rglob("events.out.tfevents.*"))
    assert b"seed: 314" in raw_bytes and b"final_loss" in raw_bytes


def test_tensorboard_logger_rank_noop_and_exception_flush(tmp_path: Path) -> None:
    """Spec 6 / Section 9.7: rank>0 is a no-op; rank 0 flushes and closes on exception."""
    noop_dir = tmp_path / "tb_rank1"
    with TensorBoardLogger(noop_dir, rank=1) as tb_noop:
        tb_noop.log_loss("total", 1.0, 1)
        tb_noop.log_metric("acc", 0.9, 1)
        tb_noop.log_text("cfg", "noop", 0)
        tb_noop.log_hparams({"lr": 1e-3}, {"loss": 1.0})
    assert list(noop_dir.rglob("events.out.tfevents.*")) == []

    crash_dir = tmp_path / "tb_crash"
    with pytest.raises(ValueError, match="nan loss"):
        with TensorBoardLogger(crash_dir, rank=0) as tb_err:
            tb_err.log_loss("total", 2.25, 4)
            raise ValueError("nan loss")
    acc = EventAccumulator(str(crash_dir))
    acc.Reload()
    events = acc.Scalars("train/loss/total")
    assert len(events) == 1 and events[0].step == 4
    # 1e-6 relative tolerance accounts for float32 SummaryProto serialization.
    assert events[0].value == pytest.approx(2.25, rel=1e-6)


def test_tensorboard_logger_purge_step_on_resume(tmp_path: Path) -> None:
    """Spec 6 / Section 9.7: purge_step purges stale events at or after resumed step."""
    resume_dir = tmp_path / "tb_resume"
    with TensorBoardLogger(resume_dir, rank=0) as first_tb:
        first_tb.log_loss("total", 1.0, 1)
        first_tb.log_loss("total", 99.0, 5)
    with TensorBoardLogger(resume_dir, rank=0, purge_step=5) as resumed_tb:
        resumed_tb.log_loss("total", 0.5, 5)
    acc = EventAccumulator(str(resume_dir))
    acc.Reload()
    events = acc.Scalars("train/loss/total")
    assert [event.step for event in events] == [1, 5]
    # 1e-6 relative tolerance accounts for float32 SummaryProto serialization.
    assert events[1].value == pytest.approx(0.5, rel=1e-6)
