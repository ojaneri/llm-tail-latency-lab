"""Energy per output token for every cell of the x8 sweeps (journal 01 §2h).

    python scripts/energy_x8.py --power results/mi300x8-run/power.jsonl \
        --sweep results/mi300x8-02b-tp-7b [--sweep ...] [--out energy.json]

For a cell with tensor-parallel degree t, energy is the trapezoidal integral of the summed
package power of GPUs 0..t-1 (vLLM places ranks on the first t visible devices) from the first
request sent to the last token received, over all repetitions' own windows. Energy per output
token = energy / output tokens of that window. Idle power is not subtracted: a GPU held by the
server draws it, and the operator pays for it. Above-idle energy is reported alongside, with
idle = median package power of each GPU over samples where its use was 0 %.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
from pathlib import Path

PKEY = "Current Socket Graphics Package Power (W)"


def card_power(cards: dict, i: int) -> float | None:
    c = cards.get(f"card{i}") or {}
    v = c.get(PKEY)
    if v is None:                       # other ROCm releases name the field differently
        v = next((x for k, x in c.items() if "Power" in k and "(W)" in k), None)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_power(path: Path) -> list[tuple[int, dict]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
            rows.append((d["mono_ns"], d["cards"]))
        except (ValueError, KeyError):
            pass
    return rows


def integrate(rows, gpus: list[int], t0: int, t1: int) -> tuple[float, int]:
    pts = []
    for ns, cards in rows:
        if t0 <= ns <= t1:
            ps = [card_power(cards, g) for g in gpus]
            if all(p is not None for p in ps):
                pts.append((ns, sum(ps)))
    e = sum((b[0] - a[0]) / 1e9 * (a[1] + b[1]) / 2 for a, b in zip(pts, pts[1:]))
    if len(pts) >= 2:                   # extend the mean power over the uncovered window edges
        covered = (pts[-1][0] - pts[0][0]) / 1e9
        e *= ((t1 - t0) / 1e9) / covered if covered > 0 else 1
    return e, len(pts)


def idle_power(rows, n_gpus: int = 8) -> dict[int, float]:
    out = {}
    for g in range(n_gpus):
        vals = []
        for _, cards in rows:
            c = cards.get(f"card{g}") or {}
            use = next((x for k, x in c.items() if k.startswith("GPU use")), None)
            p = card_power(cards, g)
            if p is not None and use is not None and str(use).strip() == "0":
                vals.append(p)
        if vals:
            out[g] = statistics.median(vals)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--power", required=True, type=Path)
    ap.add_argument("--sweep", action="append", default=[])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--gpu-order", default="",
                    help="rocm-smi card of each torch device, e.g. 3,2,1,0; default: the same index")
    args = ap.parse_args(argv)
    rows = load_power(args.power)
    idle = idle_power(rows)
    order = [int(x) for x in args.gpu_order.split(",") if x] or list(range(8))
    result = {"idle_w": idle, "cells": []}
    for sweep in args.sweep:
        for f in sorted(glob.glob(str(Path(sweep) / "*-r*.json"))):
            if f.endswith(".accuracy.json"):
                continue
            cell = json.loads(Path(f).read_text(encoding="utf-8"))
            t = int(cell["server_config"].get("tp", 1))
            reqs = [json.loads(l) for l in (Path(sweep) / cell["raw_requests_file"]).read_text(
                encoding="utf-8").splitlines() if l.strip()]
            ok = [r for r in reqs if not r.get("error") and r.get("t_last")]
            if not ok:
                continue
            t0, t1 = min(r["t_send"] for r in ok), max(r["t_last"] for r in ok)
            tokens = sum(r.get("output_len") or 0 for r in ok)
            gpus = order[:t]
            e, n = integrate(rows, gpus, t0, t1)
            e_idle = sum(idle.get(g, 0.0) for g in gpus) * (t1 - t0) / 1e9
            m = re.search(r"concurrency(\d+)", cell["cell"])
            result["cells"].append({
                "sweep": cell["sweep"], "cell": cell["cell"], "tp": t,
                "concurrency": int(m.group(1)) if m else None, "rep": cell["repetition"],
                "window_s": (t1 - t0) / 1e9, "power_samples": n, "output_tokens": tokens,
                "energy_j": e, "j_per_token": e / tokens if tokens and n >= 2 else None,
                "j_per_token_above_idle": (e - e_idle) / tokens if tokens and n >= 2 else None,
                "mean_power_w": e / ((t1 - t0) / 1e9) if n >= 2 else None})
    for c in result["cells"]:
        if c["j_per_token"] is not None:
            print(f"{c['sweep']:22s} tp{c['tp']} c={c['concurrency']:>4} r{c['rep']}  "
                  f"{c['mean_power_w']:7.0f} W  {c['j_per_token']:.3f} J/tok  "
                  f"({c['j_per_token_above_idle']:.3f} above idle, {c['power_samples']} samples)")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
