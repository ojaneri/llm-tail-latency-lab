"""Comparative plots from a sweep's summary.csv (run benchmarks.summarize first).

    python -m benchmarks.plot_results results/01-baseline-prefill-vs-decode

Figures (PNG + PDF in <sweep_dir>/plots/):
  latency_throughput_<workload>  p99 TPOT vs output tokens/s, one line per server config
  ttft_vs_load_<workload>        p50 and p99 TTFT vs load level
  quant_tradeoff                 throughput speedup vs perplexity delta; cells whose
                                 quality check did not pass are drawn hollow and labelled

Repetitions are aggregated by the median; whiskers span min..max across repetitions.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load(sweep_dir: Path) -> list[dict]:
    with open(sweep_dir / "summary.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def agg(rows, group_keys, value_key):
    """{group: (median, min, max)} over repetitions."""
    g = defaultdict(list)
    for r in rows:
        v = _f(r[value_key])
        if v is not None:
            g[tuple(r[k] for k in group_keys)].append(v)
    return {k: (median(v), min(v), max(v)) for k, v in g.items()}


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def latency_throughput(rows, out: Path) -> None:
    for wl in sorted({r["workload"] for r in rows}):
        sub = [r for r in rows if r["workload"] == wl]
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for sid in sorted({r["server_id"] for r in sub}):
            s = [r for r in sub if r["server_id"] == sid]
            x = agg(s, ["load"], "out_tok_s")
            y = agg(s, ["load"], "tpot_p99")
            loads = sorted((k for k in x if k in y), key=lambda k: float(k[0]))
            ax.errorbar([x[k][0] for k in loads], [y[k][0] for k in loads],
                        yerr=[[y[k][0] - y[k][1] for k in loads], [y[k][2] - y[k][0] for k in loads]],
                        marker="o", ms=3, capsize=2, label=sid)
        ax.set_xlabel("output throughput (tokens/s)")
        ax.set_ylabel("p99 TPOT (ms)")
        ax.set_title(wl)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
        _save(fig, out, f"latency_throughput_{wl}")


def ttft_vs_load(rows, out: Path) -> None:
    for wl in sorted({r["workload"] for r in rows}):
        sub = [r for r in rows if r["workload"] == wl]
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for sid in sorted({r["server_id"] for r in sub}):
            s = [r for r in sub if r["server_id"] == sid]
            for q, style in (("ttft_p50", "--"), ("ttft_p99", "-")):
                y = agg(s, ["load"], q)
                loads = sorted(y, key=lambda k: float(k[0]))
                ax.plot([float(k[0]) for k in loads], [y[k][0] for k in loads], style,
                        marker="o", ms=3, label=f"{sid} {q[-3:]}")
        ax.set_xlabel(f"load ({sub[0]['load_mode']})")
        ax.set_ylabel("TTFT (ms)")
        ax.set_yscale("log")
        ax.set_title(wl)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=6)
        _save(fig, out, f"ttft_vs_load_{wl}")


def quant_tradeoff(rows, out: Path) -> None:
    pts = [r for r in rows if r["speedup"] and r["speedup"] != "1.00 (ref)"]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for r in pts:
        dx = _f(r["ppl_delta"])
        sp = _f(r["speedup"])
        if dx is None:
            continue
        ok = r["quality"] == "ok"
        ax.scatter(dx * 100, sp if sp is not None else 1.0,
                   facecolors="C0" if ok else "none", edgecolors="C0" if ok else "C3")
        if not ok:
            ax.annotate(r["quality"], (dx * 100, sp or 1.0), fontsize=5, color="C3")
    ax.axhline(1.0, color="grey", lw=0.8)
    ax.axvline(0.0, color="grey", lw=0.8)
    ax.set_xlabel("perplexity increase vs reference (%)")
    ax.set_ylabel("throughput speedup vs reference")
    ax.grid(alpha=0.3)
    _save(fig, out, "quant_tradeoff")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_dir", type=Path)
    args = ap.parse_args(argv)
    rows = load(args.sweep_dir)
    out = args.sweep_dir / "plots"
    latency_throughput(rows, out)
    ttft_vs_load(rows, out)
    quant_tradeoff(rows, out)
    print(f"plots -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
