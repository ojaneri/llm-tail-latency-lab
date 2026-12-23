"""Parse a sweep's result files into one table (CSV + Markdown), joining the accuracy
checks so that every throughput number sits next to its quality verdict.

    python -m benchmarks.summarize results/03-quantization-vs-accuracy-tradeoff

A speedup is printed only for cells whose accuracy check ran and passed; otherwise the
column says why not. That rule is the point of this file.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from .accuracy import agreement

COLUMNS = ["cell", "server_id", "tp", "quant", "workload", "load_mode", "load", "rep",
           "requests", "errors", "out_tok_s", "ttft_p50", "ttft_p99", "tpot_p50", "tpot_p99",
           "itl_p99", "slo_attainment", "peak_vram_mib", "throttled", "ppl", "ppl_delta",
           "greedy_agreement", "decode_match", "decode_gap", "quality", "speedup"]


def load_cells(sweep_dir: Path) -> list[dict]:
    cells = []
    for p in sorted(sweep_dir.glob("*.json")):
        if p.name.endswith(".accuracy.json"):
            continue
        cells.append(json.loads(p.read_text(encoding="utf-8")))
    return cells


def load_accuracy(sweep_dir: Path, server_id: str) -> dict | None:
    p = sweep_dir / f"{server_id}.accuracy.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def rows(sweep_dir: Path, reference_quant: str, max_ppl_delta: float,
         min_agreement: float, max_decode_drop: float = 0.05) -> list[dict]:
    cells = load_cells(sweep_dir)
    acc = {c["server_id"]: load_accuracy(sweep_dir, c["server_id"]) for c in cells}

    def ref_acc(tp):
        for c in cells:
            if c["server_config"].get("quant") == reference_quant and c["server_config"].get("tp") == tp:
                return acc.get(c["server_id"])
        for c in cells:
            if c["server_config"].get("quant") == reference_quant:
                return acc.get(c["server_id"])
        return None

    def key(c):
        return (c["server_config"].get("tp"), c["workload"]["name"], c["load"]["value"], c["repetition"])

    ref_tput = {key(c): c["summary"].get("output_tokens_per_s") for c in cells
                if c["server_config"].get("quant") == reference_quant}

    out = []
    for c in cells:
        s, cfg = c["summary"], c["server_config"]
        a, ra = acc.get(c["server_id"]), ref_acc(cfg.get("tp"))
        ppl = (a or {}).get("perplexity") or {}
        ref_ppl = (ra or {}).get("perplexity") or {}
        ppl_delta = (ppl["ppl"] / ref_ppl["ppl"] - 1) if ppl.get("ppl") and ref_ppl.get("ppl") else None
        agree = agreement(a["greedy"], ra["greedy"]) if a and ra and a.get("greedy") and ra.get("greedy") else None

        dec, ref_dec = (a or {}).get("decode") or {}, (ra or {}).get("decode") or {}
        decode_drop = (ref_dec["match"] - dec["match"]) if "match" in dec and "match" in ref_dec else None
        # Perplexity is computed in the prefill pass and never reads a quantized KV cache, so
        # such an arm needs the decode check; without it there is no quality evidence.
        kv_quant = cfg.get("kv_cache_dtype") not in (None, "auto")

        if cfg.get("comparable") is False:
            ppl_delta, agree = None, None
            quality = "n/a (different model)"
        elif not a or a.get("status") not in ("ok",) or ppl_delta is None:
            quality = f"unverified ({(a or {}).get('status', 'missing')})"
        elif ppl_delta > max_ppl_delta or (agree is not None and agree < min_agreement) \
                or (decode_drop is not None and decode_drop > max_decode_drop):
            quality = "FAILED"
        elif kv_quant and decode_drop is None:
            quality = "unverified (KV cache not checked)"
        else:
            quality = "ok"

        tput = s.get("output_tokens_per_s")
        ref = ref_tput.get(key(c))
        if cfg.get("quant") == reference_quant:
            speedup = "1.00 (ref)"
        elif cfg.get("comparable") is False:
            speedup = "n/a: different model"
        elif quality != "ok":
            speedup = "n/a: quality " + quality
        elif tput and ref:
            speedup = f"{tput / ref:.2f}"
        else:
            speedup = "n/a: no reference cell"

        out.append({
            "cell": c["cell"], "server_id": c["server_id"], "tp": cfg.get("tp"),
            "quant": cfg.get("quant"), "workload": c["workload"]["name"],
            "load_mode": c["load"]["mode"], "load": c["load"]["value"], "rep": c["repetition"],
            "requests": s["requests"], "errors": s["errors"], "out_tok_s": tput,
            "ttft_p50": s["ttft_ms"]["p50"], "ttft_p99": s["ttft_ms"]["p99"],
            "tpot_p50": s["tpot_ms"]["p50"], "tpot_p99": s["tpot_ms"]["p99"],
            "itl_p99": s["itl_ms"]["p99"], "slo_attainment": s.get("slo_attainment"),
            "peak_vram_mib": c["gpu_telemetry"].get("peak_mem_mib_total"),
            "throttled": c["gpu_telemetry"].get("throttled"),
            "ppl": ppl.get("ppl"), "ppl_delta": ppl_delta, "greedy_agreement": agree,
            "decode_match": dec.get("match"), "decode_gap": dec.get("mean_gap"),
            "quality": quality, "speedup": speedup,
        })
    return out


def _fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return "—" if math.isnan(v) else (f"{v:.3g}" if abs(v) < 1000 else f"{v:,.0f}")
    return str(v)


def write(rows_: list[dict], sweep_dir: Path) -> None:
    with open(sweep_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows_)
    md = ["| " + " | ".join(COLUMNS[1:]) + " |", "|" + "---|" * (len(COLUMNS) - 1)]
    md += ["| " + " | ".join(_fmt(r[c]) for c in COLUMNS[1:]) + " |" for r in rows_]
    (sweep_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_dir", type=Path)
    ap.add_argument("--reference-quant", default="bf16")
    ap.add_argument("--max-ppl-delta", type=float, default=0.02,
                    help="relative perplexity increase tolerated vs reference (state it in the journal)")
    ap.add_argument("--min-agreement", type=float, default=0.5,
                    help="minimum greedy-token agreement vs reference")
    ap.add_argument("--max-decode-drop", type=float, default=0.05,
                    help="tolerated drop in decode_match vs reference, absolute (d-0016)")
    args = ap.parse_args(argv)
    r = rows(args.sweep_dir, args.reference_quant, args.max_ppl_delta, args.min_agreement,
             args.max_decode_drop)
    write(r, args.sweep_dir)
    print(f"{len(r)} cells -> {args.sweep_dir / 'summary.csv'}, summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
