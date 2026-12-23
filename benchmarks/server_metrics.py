"""Scrape the inference server's own Prometheus ``/metrics`` endpoint during a measurement.

The client sees latency; only the engine sees why. A cell whose tail grew because requests
waited in the engine queue, because the KV cache filled and sequences were preempted, or
because the prefix cache stopped hitting looks identical from the client side. This module
polls ``/metrics`` in a background thread while the load runs and reduces the scrapes to:

* gauges (``vllm:num_requests_running``, ``vllm:num_requests_waiting``,
  ``vllm:kv_cache_usage_perc``...): min / mean / max / last over the window;
* counters (``vllm:num_preemptions_total``, ``vllm:prefix_cache_hits_total``...): the
  increase between the first and the last scrape, so a server reused across cells does not
  leak earlier cells into this one;
* histograms (``vllm:time_to_first_token_seconds``...): the increase of ``_count`` and
  ``_sum`` and therefore the engine-side mean over the window.

Every series of every metric family is kept, so llama.cpp (``llama-server --metrics``,
``llamacpp:*``) and future vLLM names are recorded without code changes; a few derived
ratios are added when the vLLM names are present. The parser handles the Prometheus text
exposition format only (no external dependency).
"""
from __future__ import annotations

import math
import re
import threading
import time
import urllib.request

_SAMPLE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{.*\})?\s+(\S+)(?:\s+\d+)?$')
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')
# Labels that only identify the deployment; dropping them keeps keys short and stable.
_NOISE_LABELS = {"model_name", "engine"}


def parse_prometheus(text: str) -> tuple[dict[str, str], dict[str, float]]:
    """Return ({family: type}, {series_key: value}) for one scrape.

    ``series_key`` is the sample name plus its non-identifying labels, e.g.
    ``vllm:time_to_first_token_seconds_bucket{le="0.1"}``.
    """
    types: dict[str, str] = {}
    values: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            parts = line.split(None, 3)
            if len(parts) == 4 and parts[1] == "TYPE":
                types[parts[2]] = parts[3].strip()
            continue
        m = _SAMPLE.match(line)
        if not m:
            continue
        name, labels, raw = m.groups()
        try:
            value = float(raw)
        except ValueError:
            continue
        key = name
        if labels:
            kept = [(k, v) for k, v in _LABEL.findall(labels) if k not in _NOISE_LABELS]
            if kept:
                key += "{" + ",".join(f'{k}="{v}"' for k, v in sorted(kept)) + "}"
        values[key] = value
    return types, values


def _family(sample_key: str, types: dict[str, str]) -> tuple[str, str]:
    """Map a sample to (family, type). Handles _total, _bucket, _sum, _count, _created."""
    name = sample_key.split("{", 1)[0]
    if name in types:
        return name, types[name]
    for suffix in ("_total", "_bucket", "_sum", "_count", "_created"):
        if name.endswith(suffix) and name[: -len(suffix)] in types:
            return name[: -len(suffix)], types[name[: -len(suffix)]]
    return name, "untyped"


def http_text(url: str, timeout: float = 5.0) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 (local URL)
            return r.read().decode("utf-8", errors="replace") if r.status == 200 else None
    except Exception:  # noqa: BLE001 -- an unreachable endpoint is recorded, not fatal
        return None


class ServerMetricsMonitor:
    """Context manager: scrape ``<base_url>/metrics`` every ``interval_s`` while open.

    One scrape is taken on entry and one on exit, so counter deltas cover the whole
    measurement even when it is shorter than the interval.
    """

    def __init__(self, base_url: str, interval_s: float = 1.0, path: str = "/metrics"):
        self.url = base_url.rstrip("/") + path
        self.interval_s = interval_s
        self.types: dict[str, str] = {}
        self.scrapes: list[tuple[float, dict[str, float]]] = []
        self.failures = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def scrape(self) -> None:
        text = http_text(self.url)
        if text is None:
            self.failures += 1
            return
        types, values = parse_prometheus(text)
        self.types.update(types)
        self.scrapes.append((time.time(), values))

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.scrape()

    def __enter__(self) -> "ServerMetricsMonitor":
        self.scrape()
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=10)
        self.scrape()

    # ------------------------------------------------------------------ reduction
    def summary(self) -> dict:
        out: dict = {"url": self.url, "scrapes": len(self.scrapes),
                     "failures": self.failures, "interval_s": self.interval_s}
        if len(self.scrapes) < 2:
            out["note"] = "fewer than two successful scrapes; nothing to reduce"
            return out
        t0, first = self.scrapes[0]
        t1, last = self.scrapes[-1]
        out["window_s"] = round(t1 - t0, 3)
        gauges: dict[str, dict] = {}
        counters: dict[str, float] = {}
        histograms: dict[str, dict] = {}
        keys = set().union(*(v.keys() for _, v in self.scrapes))
        for key in sorted(keys):
            family, kind = _family(key, self.types)
            name = key.split("{", 1)[0]
            if name.endswith("_created"):
                continue
            if kind == "gauge":
                series = [v[key] for _, v in self.scrapes if key in v and math.isfinite(v[key])]
                if series:
                    gauges[key] = {"min": min(series), "mean": sum(series) / len(series),
                                   "max": max(series), "last": series[-1], "n": len(series)}
            elif kind == "counter":
                if key in first and key in last:
                    counters[key] = last[key] - first[key]
            elif kind == "histogram" and (name.endswith("_sum") or name.endswith("_count")):
                labels = key[len(name):]
                h = histograms.setdefault(family + labels, {})
                if key in first and key in last:
                    h["count" if name.endswith("_count") else "sum"] = last[key] - first[key]
        for h in histograms.values():
            if h.get("count"):
                h["mean"] = h.get("sum", 0.0) / h["count"]
        out.update(gauges=gauges, counters=counters, histograms=histograms)
        out["derived"] = _derived(gauges, counters)
        return out


def _derived(gauges: dict, counters: dict) -> dict:
    """A few ratios the book and the journals read directly. Absent inputs -> absent keys."""
    d: dict = {}
    q = counters.get("vllm:prefix_cache_queries_total")
    h = counters.get("vllm:prefix_cache_hits_total")
    if q:
        d["prefix_cache_hit_rate"] = (h or 0.0) / q
    if "vllm:num_preemptions_total" in counters:
        d["preemptions"] = counters["vllm:num_preemptions_total"]
    for g, k in (("vllm:num_requests_waiting", "max_waiting"),
                 ("vllm:num_requests_running", "max_running"),
                 ("vllm:kv_cache_usage_perc", "max_kv_cache_usage")):
        if g in gauges:
            d[k] = gauges[g]["max"]
    acc = counters.get("vllm:spec_decode_num_accepted_tokens_total")
    drf = counters.get("vllm:spec_decode_num_draft_tokens_total")
    if drf:
        d["spec_acceptance_rate"] = (acc or 0.0) / drf
    return d
