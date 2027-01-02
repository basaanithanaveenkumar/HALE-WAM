"""VLA Logging Config."""

from __future__ import annotations

from pydantic import Field

from Navik_VLA.core.config.sections.base import VLASection


class VLALoggingConfig(VLASection):
    ARGS = {
        "log_every": "log_every",
        "tensorboard_dir": "tensorboard_dir",
        "tb_run_name": "tb_run_name",
        "tb_image_every": "tb_image_every",
        "tb_tpv_diagnostics": "tb_tpv_diagnostics",
        "gpu_monitor": "gpu_monitor",
        "gpu_gap_threshold": "gpu_gap_threshold",
    }

    log_every: int = 10
    tensorboard_dir: str = "runs"          # "" disables TensorBoard
    tb_run_name: str = ""                  # default: timestamp
    tb_image_every: int = 0
    tb_tpv_diagnostics: bool = False       # heavy per-epoch encoder attention + TPV TensorBoard diagnostics
    gpu_monitor: bool = False              # track NVML GPU utilization & idle gaps per phase
    gpu_gap_threshold: float = Field(20.0, ge=0.0, le=100.0)
