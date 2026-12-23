"""Latency statistics: percentiles with distribution-free confidence intervals, SLO
attainment and throughput. Pure Python so it can be unit-tested without numpy."""
from __future__ import annotations

import math
from statistics import NormalDist

PERCENTILES = (50, 95, 99)


def percentile(sorted_x: list[float], q: float) -> float:
    """Linear-interpolated percentile (numpy's default method). ``q`` in [0, 100]."""
    if not sorted_x:
        return math.nan
    pos = (len(sorted_x) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return sorted_x[lo] + (sorted_x[hi] - sorted_x[lo]) * (pos - lo)


def quantile_ci(sorted_x: list[float], q: float, conf: float = 0.95):
    """Distribution-free CI for the q-th percentile from order statistics.

    The rank of the true quantile among n samples is Binomial(n, q/100); the CI is the
    pair of order statistics bracketing that rank with probability ``conf``.
    ponytail: normal approximation to the binomial -- fine for n*p*(1-p) >~ 10, which the
    protocol's sample sizes guarantee; the exact path is to invert the binomial CDF.
    Returns None when n is too small for the interval to exist (see min_samples()).
    """
    n = len(sorted_x)
    if n == 0:
        return None
    p = q / 100.0
    z = NormalDist().inv_cdf(0.5 + conf / 2)
    sd = math.sqrt(n * p * (1 - p))
    lo_rank = math.floor(n * p - z * sd)       # 1-based ranks
    hi_rank = math.ceil(n * p + z * sd) + 1
    if lo_rank < 1 or hi_rank > n:
        return None
    return (sorted_x[lo_rank - 1], sorted_x[hi_rank - 1])


def min_samples(q: float, conf: float = 0.95) -> int:
    """Smallest n for which quantile_ci(q) exists: plan sample sizes with this."""
    n = 1
    while quantile_ci(list(range(n)), q, conf) is None:
        n += 1
    return n


def describe(values: list[float], conf: float = 0.95) -> dict:
    """p50/p95/p99 with CIs, plus mean and n. Means are reported, never headlined."""
    xs = sorted(v for v in values if v is not None and not math.isnan(v))
    out: dict = {"n": len(xs), "mean": (sum(xs) / len(xs)) if xs else math.nan}
    for q in PERCENTILES:
        out[f"p{q}"] = percentile(xs, q)
        ci = quantile_ci(xs, q, conf)
        out[f"p{q}_ci"] = list(ci) if ci else None
    return out


def per_request_latencies(rec: dict) -> dict:
    """TTFT, TPOT, E2E (ms) for one request record from the load generator."""
    if rec.get("error") or rec.get("t_first") is None:
        return {"ttft_ms": None, "tpot_ms": None, "e2e_ms": None}
    ttft = (rec["t_first"] - rec["t_send"]) / 1e6
    e2e = (rec["t_last"] - rec["t_send"]) / 1e6
    n_out = rec.get("output_len") or 0
    tpot = (rec["t_last"] - rec["t_first"]) / 1e6 / (n_out - 1) if n_out > 1 else None
    return {"ttft_ms": ttft, "tpot_ms": tpot, "e2e_ms": e2e}


def slo_attainment(records: list[dict], ttft_ms: float, tpot_ms: float) -> float:
    """Fraction of ALL requests (failed ones count as misses) meeting both SLOs."""
    if not records:
        return math.nan
    ok = 0
    for r in records:
        lat = per_request_latencies(r)
        if lat["ttft_ms"] is None:
            continue
        if lat["ttft_ms"] <= ttft_ms and (lat["tpot_ms"] is None or lat["tpot_ms"] <= tpot_ms):
            ok += 1
    return ok / len(records)


def summarize(records: list[dict], slo: dict | None = None, conf: float = 0.95,
              skip_first: int = 0) -> dict:
    """Aggregate one measured cell.

    ``skip_first`` (closed loop: the concurrency c) adds a ``steady`` block with the latency
    statistics of the requests sent after the first c. The measured phase of a closed loop
    starts with c simultaneous requests, and that burst dominates the tail (journal 05 §5b).
    The top-level statistics stay over all requests, so older results remain comparable.
    """
    good = [r for r in records if not r.get("error") and r.get("t_first") is not None]
    lats = [per_request_latencies(r) for r in good]
    itl = [x for r in good for x in r.get("itl_ms", [])]
    out = {
        "requests": len(records),
        "errors": len(records) - len(good),
        "ttft_ms": describe([l["ttft_ms"] for l in lats], conf),
        "tpot_ms": describe([l["tpot_ms"] for l in lats], conf),
        "itl_ms": describe(itl, conf),
        "e2e_ms": describe([l["e2e_ms"] for l in lats], conf),
    }
    if good:
        t0 = min(r["t_send"] for r in good)
        t1 = max(r["t_last"] for r in good)
        span_s = max((t1 - t0) / 1e9, 1e-9)
        out_tokens = sum(r.get("output_len") or 0 for r in good)
        in_tokens = sum(r.get("input_len") or 0 for r in good)
        out["duration_s"] = span_s
        out["output_tokens_per_s"] = out_tokens / span_s
        out["total_tokens_per_s"] = (out_tokens + in_tokens) / span_s
        out["requests_per_s"] = len(good) / span_s
    if slo:
        out["slo"] = dict(slo)
        out["slo_attainment"] = slo_attainment(records, slo["ttft_ms"], slo["tpot_ms"])
    if skip_first > 0 and len(records) > skip_first:
        rest = sorted(records, key=lambda r: r.get("t_send", 0))[skip_first:]
        rest_good = [per_request_latencies(r) for r in rest if not r.get("error") and r.get("t_first") is not None]
        out["steady"] = {
            "skipped_first": skip_first,
            "ttft_ms": describe([l["ttft_ms"] for l in rest_good], conf),
            "tpot_ms": describe([l["tpot_ms"] for l in rest_good], conf),
            "e2e_ms": describe([l["e2e_ms"] for l in rest_good], conf),
        }
        if slo:
            out["steady"]["slo_attainment"] = slo_attainment(rest, slo["ttft_ms"], slo["tpot_ms"])
    return out
