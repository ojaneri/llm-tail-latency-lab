"""Log per-GPU power, clocks and temperature once per interval, stamped with the monotonic clock.

    python3 -m benchmarks.power_log --out results/mi300x8-run/power.jsonl --interval 1

Each line is {"mono_ns", "wall", "cards": {...}} with the JSON of `rocm-smi --showpower
--showclocks --showtemp --showuse --json` (or nvidia-smi fields on NVIDIA). The request records
of `benchmarks.client` use time.perf_counter_ns(), which on Linux is the same monotonic clock,
so `scripts/energy_x8.py` can integrate power over the exact window of each cell (journal 01 §2h).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time

NV = "index,power.draw,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu"


def sample() -> dict:
    if shutil.which("rocm-smi"):
        r = subprocess.run(["rocm-smi", "--showpower", "--showclocks", "--showtemp", "--showuse",
                            "--json"], capture_output=True, text=True, timeout=20)
        return json.loads(r.stdout[r.stdout.find("{"):]) if "{" in r.stdout else {"raw": r.stdout[-500:]}
    r = subprocess.run(["nvidia-smi", f"--query-gpu={NV}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=20)
    out = {}
    for line in r.stdout.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        out[f"card{f[0]}"] = {"Current Socket Graphics Package Power (W)": f[1], "sclk": f[2],
                              "mclk": f[3], "temp": f[4], "use": f[5]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=1.0)
    args = ap.parse_args(argv)
    with open(args.out, "a", encoding="utf-8") as fh:
        while True:
            t0 = time.monotonic()
            mono = time.perf_counter_ns()
            try:
                cards = sample()
            except Exception as e:          # keep logging; one bad sample is not fatal
                cards = {"error": repr(e)}
            fh.write(json.dumps({"mono_ns": mono, "wall": time.time(), "cards": cards}) + "\n")
            fh.flush()
            time.sleep(max(0.0, args.interval - (time.monotonic() - t0)))


if __name__ == "__main__":
    raise SystemExit(main())
