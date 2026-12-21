"""Unit tests for GpuUtilizationMonitor, max_episodes=1 caps, and nimbus YAML configs."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import yaml
from hale_core.config.load import load_registered_config
from loguru import logger

import Halo_VLA.rl.config.vlm_ppo_config  # noqa: F401
from Halo_VLA.core.config.run_config import load_vla_config
from Halo_VLA.data.datasets.hf_streaming.hf_streaming_config import HFStreamingConfig
from Halo_VLA.data.datasets.simulation_bc_dataset import SimulationBCDataset
from Halo_VLA.logging_utils.gpu_utilization_monitor import GpuUtilizationMonitor


def test_gpu_utilization_monitor_detects_gaps_logs_table_and_exports_json(tmp_path: Path) -> None:
    monitor = GpuUtilizationMonitor(device="cpu", poll_interval_s=0.05, gap_threshold_pct=20.0, min_drop_s=0.1)
    monitor._nvml_available = True
    monitor._gpu_name = "Fake RTX 3060"
    monitor._total_vram_mib = 12288.0
    monitor._peak_vram_mib = 4608.0

    with monitor.phase("dataloader"):
        monitor.record_synthetic_sample("dataloader", 0.10, 85.0, 40.0)
        monitor.record_synthetic_sample("dataloader", 0.15, 5.0, 2.0)
        monitor.record_synthetic_sample("dataloader", 0.15, 4.0, 2.0)
    with monitor.phase("model_step"):
        monitor.record_synthetic_sample("model_step", 0.20, 92.0, 45.0)

    summary = monitor.summary_dict()
    assert summary["nvml_available"] is True
    assert "dataloader" in summary["phases"]
    assert "model_step" in summary["phases"]
    assert summary["phases"]["dataloader"]["drop_events"] >= 1
    assert summary["overall_gap_s"] >= 0.29

    out_json = tmp_path / "gpu_utilization.json"
    monitor.save_json(out_json)
    loaded = json.loads(out_json.read_text())
    assert loaded["gpu_name"] == "Fake RTX 3060"

    messages: list[str] = []
    sink_id = logger.add(lambda msg: messages.append(str(msg)), level="INFO")
    try:
        monitor.log_summary(logger, title="midtrain_smoke")
    finally:
        logger.remove(sink_id)
    joined = "\n".join(messages)
    assert "dataloader" in joined and "model_step" in joined and "Gap(" in joined


def test_simulation_bc_max_episodes_caps_episodes() -> None:
    cfg = HFStreamingConfig(
        img_size=32,
        num_sample_frames=2,
        num_predict_frames=2,
        action_horizon=4,
        max_samples=4,
        max_episodes=1,
    )
    ds = SimulationBCDataset(
        cfg,
        sim_episodes=8,
        cameras=("overhead_cam",),
        predict_cameras=("overhead_cam",),
        task_kind="multi_task",
        num_tasks=1,
    )
    samples = list(ds)
    assert len(samples) >= 1
    assert len(ds._episode_cache) == 1


def test_all_nimbus_configs_standalone_stripped_and_smoke_ready() -> None:
    nimbus_yamls = sorted(glob.glob("configs/nimbus*/*.yaml")) + ["configs/rl/vlm_ppo_nimbus.yaml"]
    assert len(nimbus_yamls) >= 25
    for path_str in nimbus_yamls:
        raw = yaml.safe_load(Path(path_str).read_text())
        assert "inherits" not in raw and "_base_" not in raw, path_str
        if path_str.endswith(("ppo.yaml", "grpo.yaml")) or "vlm_ppo" in path_str:
            cfg = load_registered_config(path_str, schema="vlm_ppo")
            assert cfg.algorithm in ("ppo", "grpo")
        else:
            cfg = load_vla_config(path_str)
            assert cfg.model.world_model.dit.cfg_dropout_prob == 0.0
            targets = list(cfg.model.world_model.targets)
            assert "normal" not in targets
            assert "optical_flow" not in targets
            assert "depth_residual" not in targets

    qwen_pre = load_vla_config("configs/nimbus_qwen35_0_8B/pretrain.yaml")
    qwen_mid = load_vla_config("configs/nimbus_qwen35_0_8B/midtrain.yaml")
    qwen_ppo = load_registered_config("configs/nimbus_qwen35_0_8B/ppo.yaml", schema="vlm_ppo")
    assert qwen_pre.model.llm.lora_r == 124
    assert qwen_mid.model.llm.lora_r == 97
    assert qwen_ppo.trunk.llm_lora_r == 84

    for suite in ("nimbus_smoke", "nimbus_qwen35_0_8B_smoke"):
        pre_smoke = load_vla_config(f"configs/{suite}/pretrain.yaml")
        assert pre_smoke.data.max_episodes == 1
        assert pre_smoke.viz.after_training is True
        mid_smoke = load_vla_config(f"configs/{suite}/midtrain.yaml")
        assert mid_smoke.data.max_episodes == 1
        assert mid_smoke.data.sim_task == "transfer"
        assert mid_smoke.data.sim_num_tasks == 1
        assert mid_smoke.data.max_samples >= 28
        assert mid_smoke.logging.gpu_monitor is True
        ppo_smoke = load_registered_config(f"configs/{suite}/ppo.yaml", schema="vlm_ppo")
        assert ppo_smoke.task.kind == "transfer"
        assert ppo_smoke.ppo.iterations >= 8
        assert ppo_smoke.gpu_monitor is True


def test_smoke_run_summary_verifies_overfit_and_rl_success(tmp_path: Path) -> None:
    from Halo_VLA.evaluation.smoke_run_summary import SmokeRunSummary

    pre = tmp_path / "nimbus_smoke_pretrain"
    mid = tmp_path / "nimbus_smoke_midtrain"
    ppo = tmp_path / "nimbus_smoke_ppo"
    for d, is_rl in ((pre, False), (mid, False), (ppo, True)):
        d.mkdir(parents=True, exist_ok=True)
        for name in (SmokeRunSummary.RL_ARTIFACTS if is_rl else SmokeRunSummary.VLA_ARTIFACTS):
            (d / name).write_bytes(b"GIF89a")
        (d / "gpu_utilization.json").write_text(
            json.dumps({"overall_avg_gpu_pct": 85.0, "overall_gap_pct": 2.0, "peak_vram_gib": 8.75, "total_vram_gib": 12.0, "total_wall_s": 40.0})
        )
        if is_rl:
            (d / "results.json").write_text(
                json.dumps(
                    {
                        "before": {"max_lift": 0.01, "final_lift": 0.0, "success_rate": 0.0},
                        "after": {"max_lift": 0.10, "final_lift": 0.09, "success_rate": 1.0},
                        "history": [{"success_rate": 0.5}, {"success_rate": 1.0}],
                    }
                )
            )
        else:
            (d / "train.log").write_text(
                "2026-12-21 | INFO | === Epoch 1 done in 5.0s | avg lang=12.00 act=2.00 vis=5.00 total=60.00 ===\n"
                "2026-12-21 | INFO | === Epoch 12 done in 5.0s | avg lang=1.20 act=0.15 vis=1.80 total=10.50 ===\n"
            )

    summaries = SmokeRunSummary.verify_run(tier="nimbus_smoke", exp_root=tmp_path)
    assert len(summaries) == 3
    assert all(item.passed for item in summaries)
    assert "avg=85.0%" in summaries[0].gpu_line
    assert "VRAM=8.75/12.00 GiB" in summaries[0].gpu_line


def test_all_vla_configs_set_finetune_lr_to_75_pct_adjacent_to_lr() -> None:
    import pytest

    checked = 0
    for path in sorted(Path("configs").rglob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("train"), dict):
            continue
        lr_val = raw["train"].get("lr")
        if lr_val is None:
            continue
        assert raw["train"]["finetune_lr"] == pytest.approx(0.75 * float(lr_val)), str(path)
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
        lr_idx = next(i for i, line in enumerate(lines) if line.startswith("lr:"))
        assert lines[lr_idx + 1].startswith("finetune_lr:"), str(path)
        checked += 1
    assert checked >= 50
