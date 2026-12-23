"""Locate the decode knee B_meas on a throughput-vs-concurrency curve (d-0018, proposed).

The cost model predicts that decode throughput grows linearly with the batch B up to
B* = b_w P / (2W) and then flattens. The rule here, fixed before any run that tests it:

* Fit a continuous two-segment line through the origin, X(B) = s1*min(B, k) + s2*max(B - k, 0),
  by least squares on the per-level mean throughput, searching the breakpoint k in steps of
  0.5 between the second-lowest and the second-highest level.
* The knee is *located* only if the second slope is at most half the first (s2 <= 0.5 * s1)
  and at least two levels lie on each side of k. Otherwise the result is "not located".
* Verdict against the prediction: PASS if located and |k / B* - 1| <= tol (default 0.25),
  FAIL otherwise (a knee outside the tolerance, or no knee at all).
* The grid is adequate only if it has levels at most 0.125 * B* apart over [0.5 B*, 1.5 B*];
  a coarser grid cannot resolve the tolerance and the run is not a test.

    python -m benchmarks.knee --sweep results/<sweep> --workload decode-heavy --bstar 80
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
from pathlib import Path


def _fit(points: list[tuple[float, float]], k: float) -> tuple[float, float, float]:
    """Least squares of X = s1*min(B,k) + s2*max(B-k,0); returns (s1, s2, sse)."""
    a11 = a12 = a22 = b1 = b2 = 0.0
    for b, x in points:
        f1, f2 = min(b, k), max(b - k, 0.0)
        a11 += f1 * f1; a12 += f1 * f2; a22 += f2 * f2; b1 += f1 * x; b2 += f2 * x
    det = a11 * a22 - a12 * a12
    if abs(det) < 1e-12:
        return float("nan"), float("nan"), float("inf")
    s1 = (b1 * a22 - b2 * a12) / det
    s2 = (a11 * b2 - a12 * b1) / det
    sse = sum((x - s1 * min(b, k) - s2 * max(b - k, 0.0)) ** 2 for b, x in points)
    return s1, s2, sse


def locate_knee(points: list[tuple[float, float]], flat_ratio: float = 0.5) -> dict:
    """Breakpoint of the best two-segment fit, and whether it counts as a knee."""
    pts = sorted((float(b), float(x)) for b, x in points)
    levels = [b for b, _ in pts]
    if len(set(levels)) < 4:
        return {"located": False, "reason": "fewer than 4 levels"}
    lo, hi = sorted(set(levels))[1], sorted(set(levels))[-2]
    best = None
    k = lo
    while k <= hi + 1e-9:
        s1, s2, sse = _fit(pts, k)
        if best is None or sse < best[3]:
            best = (k, s1, s2, sse)
        k += 0.5
    k, s1, s2, sse = best
    below = len({b for b in levels if b < k})
    above = len({b for b in levels if b > k})
    located = s1 > 0 and s2 <= flat_ratio * s1 and below >= 2 and above >= 2
    reason = "" if located else ("second slope too steep" if s2 > flat_ratio * s1
                                 else "fewer than 2 levels on one side")
    return {"located": located, "k": k, "s1": s1, "s2": s2, "sse": sse,
            "levels_below": below, "levels_above": above, "reason": reason}


def grid_ok(levels: list[float], bstar: float, step_frac: float = 0.125) -> bool:
    """Levels at most step_frac*B* apart over [0.5 B*, 1.5 B*], with both ends covered."""
    lo, hi = 0.5 * bstar, 1.5 * bstar
    inside = sorted({float(b) for b in levels if lo <= b <= hi})
    if not inside or min(levels) > lo or max(levels) < hi:
        return False
    edges = [lo] + inside + [hi]
    return all(b - a <= step_frac * bstar + 1e-9 for a, b in zip(edges, edges[1:]))


def verdict(points: list[tuple[float, float]], bstar: float, tol: float = 0.25) -> dict:
    res = locate_knee(points)
    res["bstar"] = bstar
    res["tolerance"] = tol
    res["grid_ok"] = grid_ok([b for b, _ in points], bstar)
    if not res["grid_ok"]:
        res["verdict"] = "NOT A TEST (grid too coarse)"
    elif not res["located"]:
        res["verdict"] = "FAIL (no knee located)"
    else:
        res["rel_error"] = res["k"] / bstar - 1
        res["verdict"] = "PASS" if abs(res["rel_error"]) <= tol else "FAIL (knee outside tolerance)"
    return res


def sweep_points(sweep_dir: str, workload: str, metric: str = "output_tokens_per_s") -> list:
    """Per-level mean of `metric` over repetitions, closed-loop cells of one workload."""
    by_level: dict[float, list[float]] = {}
    for f in glob.glob(str(Path(sweep_dir) / "*.json")):
        if f.endswith(".accuracy.json"):
            continue
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        if d.get("workload", {}).get("name") != workload or d.get("load", {}).get("mode") != "concurrency":
            continue
        by_level.setdefault(float(d["load"]["value"]), []).append(d["summary"][metric])
    return [(b, statistics.mean(v)) for b, v in sorted(by_level.items())]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--workload", required=True)
    ap.add_argument("--bstar", type=float, required=True, help="predicted B*, fixed before the run")
    ap.add_argument("--tol", type=float, default=0.25)
    args = ap.parse_args(argv)
    pts = sweep_points(args.sweep, args.workload)
    print(json.dumps({"points": pts, **verdict(pts, args.bstar, args.tol)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
