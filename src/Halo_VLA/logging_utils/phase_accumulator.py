"""Per-phase NVML utilization and gap accumulator."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PhaseAccumulator:
    """Tracks wall time, GPU utilization samples, and idle gaps for one pipeline phase."""

    wall_s: float = 0.0
    gpu_sum: float = 0.0
    mem_ctrl_sum: float = 0.0
    samples: int = 0
    min_gpu: float = 100.0
    max_gpu: float = 0.0
    gap_s: float = 0.0
    drop_events: int = 0
    longest_gap_s: float = 0.0
    _current_gap_s: float = 0.0
    _counted_drop: bool = False

    def record_sample(
        self,
        dt: float,
        gpu_pct: float,
        mem_ctrl_pct: float,
        gap_threshold: float,
        min_drop_s: float,
    ) -> None:
        """Update running totals and idle-gap counters with one NVML poll sample."""
        self.samples += 1
        self.gpu_sum += gpu_pct
        self.mem_ctrl_sum += mem_ctrl_pct
        self.min_gpu = min(self.min_gpu, gpu_pct)
        self.max_gpu = max(self.max_gpu, gpu_pct)
        if gpu_pct < gap_threshold:
            self.gap_s += dt
            self._current_gap_s += dt
            self.longest_gap_s = max(self.longest_gap_s, self._current_gap_s)
            if not self._counted_drop and self._current_gap_s >= min_drop_s:
                self.drop_events += 1
                self._counted_drop = True
        else:
            self._current_gap_s = 0.0
            self._counted_drop = False
