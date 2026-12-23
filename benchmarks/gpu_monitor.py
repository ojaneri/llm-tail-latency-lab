"""Background GPU telemetry: peak VRAM, clocks, temperature, power and throttle events.

A run with a thermal or power throttle event is flagged, because a throttled GPU produces
a tail that belongs to the cooling, not to the serving system.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time

# nvidia-smi clocks event / throttle reason bits that mean "the GPU slowed itself down":
# SW power cap 0x4, HW slowdown 0x8, SW thermal 0x20, HW thermal 0x40, HW power brake 0x80.
THROTTLE_MASK = 0x4 | 0x8 | 0x20 | 0x40 | 0x80

# clocks.mem matters as much as clocks.sm: decode is bandwidth-bound, so a memory-clock drop
# slows TPOT while the SM clock looks normal (seen in sweep 01, decode-heavy c=1 r2).
NVIDIA_FIELDS = "index,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem"


class GpuMonitor:
    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.backend = "nvidia" if shutil.which("nvidia-smi") else (
            "rocm" if shutil.which("rocm-smi") else None)
        self._reason_field = self._detect_reason_field() if self.backend == "nvidia" else None

    @staticmethod
    def _detect_reason_field() -> str | None:
        for field in ("clocks_event_reasons.active", "clocks_throttle_reasons.active"):
            r = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader"],
                               capture_output=True, text=True)
            if r.returncode == 0:
                return field
        return None

    def _sample_nvidia(self) -> list[dict]:
        fields = NVIDIA_FIELDS + (f",{self._reason_field}" if self._reason_field else "")
        r = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        rows = []
        for line in r.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            def num(i):
                try:
                    return float(parts[i])
                except (ValueError, IndexError):
                    return None
            row = {"gpu": int(parts[0]), "mem_used_mib": num(1), "util_pct": num(2),
                   "temp_c": num(3), "power_w": num(4), "sm_clock_mhz": num(5),
                   "mem_clock_mhz": num(6)}
            if self._reason_field and len(parts) > 7:
                try:
                    row["throttle"] = bool(int(parts[7], 16) & THROTTLE_MASK)
                except ValueError:
                    row["throttle"] = None
            rows.append(row)
        return rows

    def _sample_rocm(self) -> list[dict]:
        # ponytail: rocm-smi output differs across ROCm releases; this reads only VRAM used
        # from the CSV form. Path out: amd-smi's JSON output once the target ROCm is fixed.
        r = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--csv"],
                           capture_output=True, text=True, timeout=10)
        rows = []
        for line in r.stdout.strip().splitlines()[1:]:
            parts = line.split(",")
            if len(parts) >= 3 and parts[0].startswith("card"):
                try:
                    rows.append({"gpu": int(parts[0][4:]), "mem_used_mib": int(parts[2]) / 2**20})
                except ValueError:
                    pass
        return rows

    def _loop(self) -> None:
        sample = self._sample_nvidia if self.backend == "nvidia" else self._sample_rocm
        while not self._stop.is_set():
            # Wall clock for humans, monotonic clock for ordering and intervals: under WSL2 the
            # wall clock stepped by about +/-6 s many times in one run (journal 05 §5d).
            t, t_mono = time.time(), time.monotonic()
            try:
                for row in sample():
                    row["t"] = t
                    row["t_mono"] = t_mono
                    self.samples.append(row)
            except (subprocess.SubprocessError, OSError):
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "GpuMonitor":
        if self.backend:
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)

    def summary(self) -> dict:
        if not self.samples:
            return {"backend": self.backend, "samples": 0}
        per_gpu: dict[int, dict] = {}
        for s in self.samples:
            g = per_gpu.setdefault(s["gpu"], {"peak_mem_mib": 0.0, "max_temp_c": None,
                                              "min_sm_clock_mhz": None, "min_mem_clock_mhz": None,
                                              "throttle_events": 0})
            if s.get("mem_used_mib") is not None:
                g["peak_mem_mib"] = max(g["peak_mem_mib"], s["mem_used_mib"])
            if s.get("temp_c") is not None:
                g["max_temp_c"] = max(g["max_temp_c"] or 0, s["temp_c"])
            if s.get("sm_clock_mhz") is not None:
                g["min_sm_clock_mhz"] = min(g["min_sm_clock_mhz"] or 1e9, s["sm_clock_mhz"])
            if s.get("mem_clock_mhz") is not None:
                g["min_mem_clock_mhz"] = min(g["min_mem_clock_mhz"] or 1e9, s["mem_clock_mhz"])
            if s.get("throttle"):
                g["throttle_events"] += 1
        return {
            "backend": self.backend,
            "samples": len(self.samples),
            "interval_s": self.interval_s,
            "peak_mem_mib_total": sum(g["peak_mem_mib"] for g in per_gpu.values()),
            "throttled": any(g["throttle_events"] for g in per_gpu.values()),
            "per_gpu": per_gpu,
        }
