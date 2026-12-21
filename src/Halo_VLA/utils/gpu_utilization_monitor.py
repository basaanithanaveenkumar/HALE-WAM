"""Thread-safe NVML GPU utilization & pipeline gap profiler with param_count-style summary tables."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from loguru import logger


@dataclass
class _PhaseAccumulator:
    """Per-phase wall time, NVML utilization samples, and low-utilization gap tracking."""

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


class GpuUtilizationMonitor:
    """Polls NVML GPU compute/memory utilization across pipeline phases and flags idle gaps.

    Designed for smoke-test diagnostics before launching multi-hour training runs: detects where
    GPU compute drops below ``gap_threshold_pct`` (e.g., dataloader CPU stalls, H2D bottlenecks,
    synchronous evaluation/visualization, or MuJoCo/VLM-judge CPU waits) and prints a formatted
    table matching :func:`Halo_VLA.utils.param_count.log_module_parameters`.
    """

    def __init__(
        self,
        *,
        device: torch.device | str | None = None,
        poll_interval_s: float = 0.1,
        gap_threshold_pct: float = 20.0,
        min_drop_s: float = 0.2,
    ) -> None:
        self.poll_interval_s = max(0.02, float(poll_interval_s))
        self.gap_threshold_pct = float(gap_threshold_pct)
        self.min_drop_s = max(0.05, float(min_drop_s))
        self._torch_device = torch.device(device) if device is not None else None

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._phase_stack: list[str] = ["other"]
        self._phases: dict[str, _PhaseAccumulator] = {}
        self._start_t: float | None = None
        self._end_t: float | None = None
        self._last_poll_t: float | None = None
        self._peak_vram_mib: float = 0.0
        self._total_vram_mib: float = 0.0
        self._gpu_name: str = "CPU / No NVML"
        self._nvml_device: Any = None
        self._nvml_available: bool = False
        self._global_gap_s: float = 0.0
        self._global_longest_gap_s: float = 0.0
        self._global_longest_gap_phase: str = ""

        self._init_nvml()

    def _init_nvml(self) -> None:
        if self._torch_device is not None and self._torch_device.type != "cuda":
            self._gpu_name = self._torch_device.type.upper()
            return
        try:
            import nvitop

            devices = nvitop.Device.all()
            if not devices:
                return
            idx = 0
            if self._torch_device is not None and self._torch_device.index is not None:
                idx = int(self._torch_device.index)
            idx = max(0, min(idx, len(devices) - 1))
            dev = devices[idx]
            self._nvml_device = dev
            self._gpu_name = str(dev.name())
            self._total_vram_mib = float(dev.memory_total()) / (1024.0 ** 2)
            self._nvml_available = True
        except Exception as exc:
            logger.debug("GpuUtilizationMonitor NVML unavailable ({}); falling back to wall-clock timers", exc)

    def _sample_once(self, dt: float, phase_name: str) -> None:
        if not self._nvml_available or self._nvml_device is None:
            return
        try:
            gpu_pct = float(self._nvml_device.gpu_utilization() or 0.0)
            mem_pct = float(self._nvml_device.memory_utilization() or 0.0)
            mem_used_mib = float(self._nvml_device.memory_used() or 0.0) / (1024.0 ** 2)
        except Exception:
            return
        with self._lock:
            acc = self._phases.setdefault(phase_name, _PhaseAccumulator())
            acc.record_sample(dt, gpu_pct, mem_pct, self.gap_threshold_pct, self.min_drop_s)
            self._peak_vram_mib = max(self._peak_vram_mib, mem_used_mib)
            if gpu_pct < self.gap_threshold_pct:
                self._global_gap_s += dt
                if acc.longest_gap_s > self._global_longest_gap_s:
                    self._global_longest_gap_s = acc.longest_gap_s
                    self._global_longest_gap_phase = phase_name

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_s):
            now = time.perf_counter()
            with self._lock:
                prev = self._last_poll_t or now
                dt = max(0.0, now - prev)
                self._last_poll_t = now
                phase_name = self._phase_stack[-1] if self._phase_stack else "other"
            self._sample_once(dt, phase_name)

    def start(self) -> GpuUtilizationMonitor:
        """Start background NVML sampling."""
        if self._thread is not None and self._thread.is_alive():
            return self
        now = time.perf_counter()
        self._start_t = now
        self._last_poll_t = now
        self._stop_event.clear()
        if self._nvml_available:
            self._sample_once(0.0, self._phase_stack[-1])
            self._thread = threading.Thread(
                target=self._poll_loop, name="hale-wam-gpu-monitor", daemon=True
            )
            self._thread.start()
        return self

    def stop(self) -> GpuUtilizationMonitor:
        """Stop background sampling and capture final PyTorch peak CUDA memory if available."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(0.5, 2.0 * self.poll_interval_s))
            self._thread = None
        now = time.perf_counter()
        if self._start_t is not None and self._end_t is None:
            self._end_t = now
        if torch.cuda.is_available():
            try:
                dev_idx = self._torch_device.index if (self._torch_device and self._torch_device.index is not None) else 0
                torch_peak_mib = float(torch.cuda.max_memory_allocated(dev_idx)) / (1024.0 ** 2)
                self._peak_vram_mib = max(self._peak_vram_mib, torch_peak_mib)
                if self._total_vram_mib <= 0.0:
                    self._total_vram_mib = float(torch.cuda.get_device_properties(dev_idx).total_memory) / (1024.0 ** 2)
            except Exception:
                pass
        return self

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Attribute wall-clock time and GPU utilization samples inside this block to ``name``."""
        with self._lock:
            self._phases.setdefault(name, _PhaseAccumulator())
            self._phase_stack.append(name)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = max(0.0, time.perf_counter() - t0)
            with self._lock:
                self._phases[name].wall_s += dt
                if len(self._phase_stack) > 1:
                    self._phase_stack.pop()

    def record_synthetic_sample(self, phase_name: str, dt: float, gpu_pct: float, mem_ctrl_pct: float = 0.0) -> None:
        """Inject a deterministic utilization sample (primarily for unit testing gap detection)."""
        with self._lock:
            acc = self._phases.setdefault(phase_name, _PhaseAccumulator())
            acc.wall_s += dt
            acc.record_sample(dt, gpu_pct, mem_ctrl_pct, self.gap_threshold_pct, self.min_drop_s)
            if gpu_pct < self.gap_threshold_pct:
                self._global_gap_s += dt
                if acc.longest_gap_s > self._global_longest_gap_s:
                    self._global_longest_gap_s = acc.longest_gap_s
                    self._global_longest_gap_phase = phase_name

    def summary_dict(self) -> dict[str, Any]:
        """Compute structured per-phase and overall GPU utilization + idle gap metrics."""
        with self._lock:
            total_wall = sum(acc.wall_s for acc in self._phases.values())
            if total_wall <= 0.0 and self._start_t is not None:
                end = self._end_t if self._end_t is not None else time.perf_counter()
                total_wall = max(1e-6, end - self._start_t)
            total_wall = max(total_wall, 1e-6)

            total_samples = sum(acc.samples for acc in self._phases.values())
            total_gpu_sum = sum(acc.gpu_sum for acc in self._phases.values())
            total_drops = sum(acc.drop_events for acc in self._phases.values())
            overall_avg_gpu = (total_gpu_sum / total_samples) if total_samples > 0 else 0.0
            overall_min_gpu = min((acc.min_gpu for acc in self._phases.values() if acc.samples > 0), default=0.0)

            phases_out: dict[str, dict[str, Any]] = {}
            top_gap_phase = ""
            top_gap_s = 0.0
            for name, acc in self._phases.items():
                if acc.wall_s <= 0.0 and acc.samples == 0:
                    continue
                avg_gpu = (acc.gpu_sum / acc.samples) if acc.samples > 0 else 0.0
                min_gpu = acc.min_gpu if acc.samples > 0 else 0.0
                avg_mem = (acc.mem_ctrl_sum / acc.samples) if acc.samples > 0 else 0.0
                share_pct = 100.0 * acc.wall_s / total_wall
                phases_out[name] = {
                    "wall_s": round(acc.wall_s, 3),
                    "share_pct": round(share_pct, 2),
                    "avg_gpu_pct": round(avg_gpu, 2),
                    "min_gpu_pct": round(min_gpu, 2),
                    "max_gpu_pct": round(acc.max_gpu, 2),
                    "avg_mem_ctrl_pct": round(avg_mem, 2),
                    "gap_s": round(acc.gap_s, 3),
                    "drop_events": int(acc.drop_events),
                    "longest_gap_s": round(acc.longest_gap_s, 3),
                    "samples": int(acc.samples),
                }
                if acc.gap_s > top_gap_s:
                    top_gap_s = acc.gap_s
                    top_gap_phase = name

            gap_pct = (100.0 * self._global_gap_s / total_wall) if total_wall > 0 else 0.0
            return {
                "gpu_name": self._gpu_name,
                "nvml_available": self._nvml_available,
                "gap_threshold_pct": self.gap_threshold_pct,
                "total_wall_s": round(total_wall, 3),
                "overall_avg_gpu_pct": round(overall_avg_gpu, 2),
                "overall_min_gpu_pct": round(overall_min_gpu, 2),
                "overall_gap_s": round(self._global_gap_s, 3),
                "overall_gap_pct": round(gap_pct, 2),
                "total_drop_events": int(total_drops),
                "longest_gap_s": round(self._global_longest_gap_s, 3),
                "longest_gap_phase": self._global_longest_gap_phase or top_gap_phase,
                "top_gap_phase": top_gap_phase,
                "peak_vram_gib": round(self._peak_vram_mib / 1024.0, 3),
                "total_vram_gib": round(self._total_vram_mib / 1024.0, 3),
                "phases": phases_out,
            }

    def log_summary(self, logger_fn=None, *, title: str = "HALE-WAM") -> dict[str, Any]:
        """Log a formatted GPU utilization & gap table matching ``log_module_parameters``."""
        log = logger_fn or logger
        stats = self.summary_dict()
        thresh = int(round(stats["gap_threshold_pct"]))

        log.info("=" * 88)
        log.info("  {} - GPU Utilization & Pipeline Gap Summary ({})", title, stats["gpu_name"])
        log.info("=" * 88)
        log.info(
            "  {:<24s} {:>9s} {:>7s} {:>9s} {:>9s} {:>11s} {:>7s}",
            "Phase",
            "Wall Time",
            "Share",
            "Avg GPU%",
            "Min GPU%",
            f"Gap(<{thresh}%)",
            "Drops",
        )
        log.info("-" * 88)

        for name, row in stats["phases"].items():
            avg_str = f"{row['avg_gpu_pct']:>7.1f}%" if row["samples"] > 0 else "     n/a"
            min_str = f"{row['min_gpu_pct']:>7.1f}%" if row["samples"] > 0 else "     n/a"
            log.info(
                "  {:<24s} {:>8.2f}s {:>6.1f}% {:>9s} {:>9s} {:>10.2f}s {:>7d}",
                name,
                row["wall_s"],
                row["share_pct"],
                avg_str,
                min_str,
                row["gap_s"],
                row["drop_events"],
            )

        log.info("-" * 88)
        vram_note = (
            f"Peak VRAM: {stats['peak_vram_gib']:.2f}/{stats['total_vram_gib']:.2f} GiB"
            if stats["total_vram_gib"] > 0
            else f"Peak VRAM: {stats['peak_vram_gib']:.2f} GiB"
        )
        overall_avg_str = f"{stats['overall_avg_gpu_pct']:>7.1f}%" if stats["nvml_available"] or any(
            r["samples"] > 0 for r in stats["phases"].values()
        ) else "     n/a"
        overall_min_str = f"{stats['overall_min_gpu_pct']:>7.1f}%" if stats["nvml_available"] or any(
            r["samples"] > 0 for r in stats["phases"].values()
        ) else "     n/a"
        log.info(
            "  {:<24s} {:>8.2f}s {:>6.1f}% {:>9s} {:>9s} {:>10.2f}s {:>7d}",
            "OVERALL",
            stats["total_wall_s"],
            100.0,
            overall_avg_str,
            overall_min_str,
            stats["overall_gap_s"],
            stats["total_drop_events"],
        )
        if stats["top_gap_phase"] and stats["overall_gap_s"] > 0.0:
            log.info(
                "  {} | Idle/Gap: {:.1f}% (longest {:.2f}s in '{}')",
                vram_note,
                stats["overall_gap_pct"],
                stats["longest_gap_s"],
                stats["longest_gap_phase"] or stats["top_gap_phase"],
            )
        else:
            log.info("  {} | Idle/Gap: {:.1f}% (no significant GPU drops detected)", vram_note, stats["overall_gap_pct"])
        log.info("=" * 88)
        return stats

    def save_json(self, path: str | Path) -> Path:
        """Persist GPU utilization summary JSON to ``path``."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.summary_dict(), indent=2), encoding="utf-8")
        return out

    def log_tensorboard(self, writer: Any, step: int = 0) -> None:
        """Write clean ``gpu/*`` scalars to a TensorBoard ``SummaryWriter``."""
        if writer is None:
            return
        stats = self.summary_dict()
        writer.add_scalar("gpu/overall_avg_util_pct", stats["overall_avg_gpu_pct"], step)
        writer.add_scalar("gpu/overall_gap_seconds", stats["overall_gap_s"], step)
        writer.add_scalar("gpu/overall_gap_pct", stats["overall_gap_pct"], step)
        writer.add_scalar("gpu/peak_vram_gib", stats["peak_vram_gib"], step)
        for name, row in stats["phases"].items():
            writer.add_scalar(f"gpu/phase_{name}_wall_s", row["wall_s"], step)
            writer.add_scalar(f"gpu/phase_{name}_avg_util_pct", row["avg_gpu_pct"], step)
            writer.add_scalar(f"gpu/phase_{name}_gap_s", row["gap_s"], step)
